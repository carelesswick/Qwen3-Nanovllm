import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse

# TODO 为什么head_dim * num_heads 现在一般不等于这个hidden_size的大小了呢？

# 从HuggingFace 的 transformers 库加载权重(model.safetensors 和 config.json)
def load_weights_from_hf(model:nn.Module,model_path:str,device:torch.device,dtype:torch.dtype):
    # import pdb;pdb.set_trace()
    from transformers import AutoModelForCausalLM
    hf_model = AutoModelForCausalLM.from_pretrained(model_path,dtype=dtype)
    hf_state_dict = hf_model.state_dict()
    
    result = model.load_state_dict(hf_state_dict,strict=False)
    if result.missing_keys:
        print(f"Missing keys when loading weights: {result.missing_keys}")
    if result.unexpected_keys:
        print(f"Unexpected keys when loading weights: {result.unexpected_keys}")

    model.to(device = device,dtype = dtype) 

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, base: float = 1000000.0):
        super().__init__()
        # Step 1: 计算 head_dim 维度上的旋转频率
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq",inv_freq)

    def forward(self, position_ids):
        # Step 2: 乘以位置 ID → 每个位置的旋转角度
        freqs = torch.outer(position_ids[0].float(),inv_freq)  # (seq_len, head_dim/2)

        # Step 3: 计算 cos/sin
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
        return emb.cos().unsqueeze(0), emb.sin().unsqueeze(0)  # (1, seq_len, head_dim)


def apply_rotary_pos_emb(q, k, cos, sin):
    """Step 4 & 5: 旋转矩阵乘法，应用到 Q 和 K"""
    cos = cos.unsqueeze(1)  # (1, 1, seq_len, head_dim)
    sin = sin.unsqueeze(1)

    def rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    q_embed = q * cos + rotate_half(q) * sin   # Step 4: 旋转
    k_embed = k * cos + rotate_half(k) * sin   # Step 5: 应用到 Q 和 K
    return q_embed, k_embed

# [B,kv_heads,S,head_dim] -> [B,num_heads,S,head_dim] 扩充第二维
def repeat_kv(x:torch.Tensor,num:int):
    if num == 1:
        return x
    b,kv_heads,s,h = x.shape
    # expand对第三个维度进行扩充，并且是不连续的 后续不能使用view进行重塑形状 只能使用reshape
    x = x[:,:,None,:,:].expand(b,kv_heads,num,s,h).reshape(b,kv_heads*num,s,h)
    return x

class Qwen3MLP(nn.Module):
    def __init__(self,config):
        super().__init__()
    
        self.gate_proj = nn.Linear(config.hidden_size,config.intermediate_size,bias=False)
        self.up_proj = nn.Linear(config.hidden_size,config.intermediate_size,bias=False)
        self.down_proj = nn.Linear(config.intermediate_size,config.hidden_size,bias=False)

    # x[B,S,H] -> [B,S,H]
    def forward(self,x:torch.Tensor):
        x1 = F.silu(self.gate_proj(x))
        x2 = self.up_proj(x)
        return self.down_proj(x1*x2)

# [B,S,H] -> [B,S,H]
class Qwen3Attention(nn.Module):
    def __init__(self,config,layer_id:int):
        super().__init__()
        self.num_heads = config.num_attention_heads # Q的头数
        self.kv_heads = config.num_key_value_heads #kv的头数
        self.kv_groups = self.num_heads // self.kv_heads

        self.head_dim = config.head_dim

        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(config.hidden_size,self.num_heads*self.head_dim,bias=False)
        self.k_proj = nn.Linear(config.hidden_size,self.kv_heads*self.head_dim,bias=False)
        self.v_proj = nn.Linear(config.hidden_size,self.kv_heads*self.head_dim,bias=False)
        self.q_norm = RMSNorm(self.head_dim,config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim,config.rms_norm_eps)

        self.out_proj = nn.Linear(self.num_heads*self.head_dim,config.hidden_size,bias=False)

    def forward(self,x:torch.Tensor,    #[B,S,H]
                causal_mask,            #[1,1,S,S]
                positional_embedding):  
        B,S,_ = x.shape 
        Q = self.q_proj(x).view(B,S,self.num_heads,self.head_dim).transpose(1,2)  #[B,num_heads,S,head_dim]
        K = self.k_proj(x).view(B,S,self.kv_heads,self.head_dim).transpose(1,2)   #[B,kv_heads,S,head_dim]
        V = self.v_proj(x).view(B,S,self.kv_heads,self.head_dim).transpose(1,2)   #[B,kv_heads,S,head_dim]

        # QK-norm
        Q = self.q_norm(Q) 
        K = self.k_norm(K)

        # 由于Q和KV的前两维不满足广播原则 因此不能进行矩阵乘法 需要对第二个维度进行扩充
        K = repeat_kv(K,self.kv_groups)
        V = repeat_kv(V,self.kv_groups)
        cos,sin = positional_embedding #TODO这个怎么得来的？我只看到这是个参数并且没有用到？
        Q,K = apply_rotary_pos_emb(Q,K,cos,sin)

        attn_scores = Q @ K.transpose(-1,-2) * self.scale + causal_mask # [B,num_heads,S,S]
        attn_probs = F.softmax(attn_scores,dim = -1,dtype=torch.float32).to(Q.dtype) # [B,num_heads,S,S]
        attn_output = attn_probs @ V                                    # [B,num_heads,S,head_dim]               
        attn_output = attn_output.transpose(1,2).contiguous().view(B,S,-1) #[B,S,numheads*head_dim]
        return self.out_proj(attn_output) #[B,S,H]



# [B,S,H] ->    
class Qwen3DecoderLayer(nn.Module):
    def __init__(self,config,layer_id:int):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size,config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size,config.rms_norm_eps)
        self.self_attn = Qwen3Attention(config,layer_id) #TODO这个layer_id是干嘛的？
        self.mlp = Qwen3MLP(config)

    def forward(self,x:torch.Tensor,causal_mask,positional_embedding):
        residual = x + self.self_attn(self.input_layernorm(x),causal_mask,positional_embedding)
        residual = residual + self.mlp(self.post_attention_layernorm(residual))
        return residual




class RMSNorm(nn.Module):
    def __init__(self,hidden_size:int,eps:float=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
    def forward(self,x:torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1,keepdim=True)+self.eps)
        return self.weight * (x / rms)
    
# 纯 Transformer 骨干网络（Backbone）只吐出每个 token 的通用高维语义特征向量 [B, S, H]，后续在Qwen3ForCausalLM可以更换不同的输出头
class Qwen3Model(nn.Module):
    def __init__(self,config):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size,config.hidden_size)
        self.rmsnorm = RMSNorm(config.hidden_size,config.rms_norm_eps)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config,i) for i in range(config.num_hidden_layers)])
        self.rotray_emb = RotaryEmbedding(config.head_dim,config.rope_theta)


    def forward(self,input_ids:torch.Tensor) -> torch.Tensor:
        B,S = input_ids.shape
        hidden_states = self.embedding(input_ids) # [B,S,H]

        # 旋转位置编码
        # 计算位置id [0,1,2....S-1] )  (S) -> (1,S) -> (B,S)
        position_ids = torch.arange(0,S,device=input_ids.device).unsqueeze(0).expand(B,-1)
        # 计算 cos/sin
        position_embedding = self.rotray_emb(position_ids)

        # 因果掩码
        causal_mask = torch.full([S,S],float("-inf"),device=input_ids.device,dtype=hidden_states.dtype)
        causal_mask = torch.triu(causal_mask,diagonal=1)
        # 扩展到四维是因为QKT都是四维张量
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0) 

        for layer in self.layers:
            hidden_states = layer(hidden_states,causal_mask,position_embedding)

        return self.rmsnorm(hidden_states) #finalRMSnorm
    
# Qwen3因果语言模型
class Qwen3ForCausalLM(nn.Module):
    def __init__(self,config):
        super().__init__() #继承了nn.Module的方法
        self.config = config
        self.model = Qwen3Model(config)

        # lm_head层 进行选词操作[B, S, H] -> [B, S, V]
        self.lm_head = nn.Linear(config.hidden_size,config.vocab_size,bias=False)
        self.final_rmsnorm = RMSNorm(config.hidden_size,config.rms_norm_eps)

    def forward(self,input_ids:torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.final_rmsnorm(Qwen3Model(input_ids)))

# TODO:这个input_ids为什么不是list类型 我写成list[torch.Tensor]不行吗
def generate(model:nn.Module,
             input_ids:torch.Tensor,
             max_new_tokens:int,
             temperature:float,
             top_k:int,
             eos_token_id:int) -> torch.Tensor:
    generated = input_ids.clone() #(batch,seq_len) 对输入(请求数,每条请求的token数量)进行复制
    for i in range(max_new_tokens):
        logits = model(generated) #(batch,seq_len,vocab_size) 经过input_ids → embed_tokens → 𝐿层 Transformer (Attention + MLP) → Final RMSNorm → lm_head → logits
        # 表示下个词在词表中对应的原始分数。
        next_logits = logits[:,-1,:] #(batch,vocab_size) 降低为二维,Pytorch中使用单个整数索引会降低该维度，-1可以确保next_logits代表的是下一个词在词表中的原始分数
        
        #采样1 贪心解码永远选择最大的概率(argmax)
        if temperature == 0:
            # argmax是torch内置函数 返回张量最大元素的索引——这个索引对应的就是所在词表中的位置
            next_token = next_logits.argmax(dim=-1,keepdim=True) #[batch,1]

        #采样2 Top-k 随机采样
        else:
            next_logits = next_logits / temperature # (batch,vocab_size)
            if top_k > 0:
                # 获得排名前topk个的分数
                topk_vals = torch.topk(next_logits,min(top_k,next_logits.size(-1))).values #(batch,k)
                next_logits = next_logits.masked_fill(next_logits < topk_vals[...,-1:],float("-inf")) # (batch,vocab_size)
            # 概率分布（和为 1，只有前 topk 个非 0）
            probs = F.softmax(next_logits,dim=-1) # (batch,vocab_size)
            # 按概率分布随机抽样
            next_token = torch.multinomial(probs,num_samples=1) # [batch,1]
        #把新的词语拼接到原始的输入Input_ids中去 
        generated =torch.cat((generated,next_token),dim=-1)
        if next_token.item() == eos_token_id: #TODO 仅支持 batch == 1
            break
    return generated #[batch_size, prompt_len + num_generated]


def main():
    # 1. 创建解析器
    parser = argparse.ArgumentParser(description="手撕Qwen-3")

    # 2. 定义参数
    parser.add_argument("--model",type=str,default="/data1/liyifan/模型/Qwen3-0.6B")
    parser.add_argument("--prompt",type=str,default="Tell me about AI")
    parser.add_argument("--max-tokens",type=int,default=128)
    parser.add_argument("--temperature",type=int,default=0)
    parser.add_argument("--top-k",type=int,default=50)

    # 3. 解析命令行输入
    args = parser.parse_args()

    device = torch.device("cuda")
    dtype = torch.bfloat16

    # 读取模型
    from transformers import AutoTokenizer,AutoConfig
    config = AutoConfig.from_pretrained(args.model)

    # 创建模型(继承了nn.Modlue)
    model = Qwen3ForCausalLM(config)

    # 加载权重
    load_weights_from_hf(model,args.model,device,dtype)
    model.eval() # 切换到推理模式（#父类方法，把模型和内部所有子模块切换到“推理模式”）

    # 推理生成
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    messages = [{"role":"user","content":args.prompt}]
    text = tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    input_ids = tokenizer.encode(text,return_tensors="pt").to(device) #(batch_size, seq_len)
    
    # 经过generated函数之后生成的形状是[batch_size, prompt_len + num_generated]
    output_ids = generate(
        model,input_ids,
        max_new_tokens = args.max_tokens, 
        temperature = args.temperature,
        top_k = args.top_k,
        eos_token_id = tokenizer.eos_token_id, 
    )

    # 切片获取新生成的token
    new_tokens = output_ids[0][input_ids.shape[1]:] 
    output_text = tokenizer.decode(new_tokens,skip_special_tokens=True)
    print('*'*60)
    print(output_text)
    print('*'*60)   
if __name__ == "__main__":
    main()