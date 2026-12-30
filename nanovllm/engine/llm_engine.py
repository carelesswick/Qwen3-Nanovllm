import atexit #atexit：Python 退出钩子，用于确保在程序意外退出或正常结束时，子进程能被优雅杀死。
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp # PyTorch 专用的多进程库，支持张量在进程间共享内存。

# 我们自定义的模块
from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        # 1) 从 kwargs 里挑出 Config 认识的字段，构造全局配置
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)

        # 把块大小同步给 Sequence（它用类变量记 block_size）
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []

        # 2) 张量并行：用 spawn 启动 rank>0 的 worker 子进程
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)

        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id

        # vLLM 的核心模块（负责管理 KV Cache 显存块的分配、抢占，以及调度哪些请求进入 prefill / decode 批次）。
        self.scheduler = Scheduler(config)
        atexit.register(self.exit)

    # 通知所有的 worker 子进程退出并回收资源（p.join()），避免多卡显存泄露。
    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()



    # add_request()创建一个推理请求
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # 检查isinstance是不是一个str对象,基本语法是：isinstance(object, classinfo)
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt) #如果传进来的prompt是字符串 那么就进行encode转换为列表
        seq = Sequence(prompt, sampling_params) #创建一个Sequence对象,创建时会自动执行Sequence 类里的 __init__() 方法
        self.scheduler.add(seq) #调用调度器的 add() 方法，把刚创建的请求传进去



    # step()执行一次调度和模型推理（一次 Prefill，或一次 Decode 迭代）：
    def step(self):
        # seqs 接收这一轮选中的请求列表，里面是请求的数量 通过索引可以得到具体的请求信息
        # is_prefill值为True或者False，True代表是Prefill阶段
        seqs, is_prefill = self.scheduler.schedule() 

        # 统计吞吐量：
        # 结果 = A if 条件 else B -> 条件成立，就取 A；否则取 B。
        # num_tokens如果是正数 那么就是Prefill 如果是负数 那么就是Decode阶段
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        

        # ModelRunner：真正执行模型计算
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)

        # 列表推导式:outputs是一个列表(当seq完成了推理时，提取seq_id和completion_token_ids为元组 作为列表的一个元素)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        
        # 在 Python 中，用逗号分隔的多个值在返回时会被自动打包成一个元组
        return outputs, num_tokens 




    def is_finished(self):
        return self.scheduler.is_finished()



    # generate() 不断调用 step，直到所有请求完成
    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        
        # tqdm是 Python 的进度条库，进度条旁显示 Prefill 和 Decode 的吞吐量
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        
        #TODO:目前如果传入了多个prompt但是只有一条List形式的，只会采纳第一条
        # 如果第二个参数sampling_params是list类型sampling_params 根据zip()的特性 只会采纳第一条prompt
        if not isinstance(sampling_params, list):
            # 如果只传了一组采样参数，就为每条 Prompt 重复引用这组参数。
            sampling_params = [sampling_params] * len(prompts)

        # 遍历prompt和对应的sp生成请求
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)

        outputs = {}
        prefill_throughput = decode_throughput = 0.
        
        while not self.is_finished(): #检查整个调度器里面还有无未完成的请求
            t = perf_counter() # 记录开始时间

            # 解包操作 接收step方法返回的元组(outputs,num_tokens)
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()

        # 按照顺序进行排列(默认升序排列),outputs从字典变成了列表[token_ids]
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        
        # outputs[token_ids] -> [{'text':"xxxx",'token_ids':[11,22,33]},{},{}]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
