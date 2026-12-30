from collections import deque

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager

# 负责决定哪些请求参与本轮推理。
class Scheduler:

    def __init__(self, config: Config):
        # max_num_seqs单轮调度的请求数量上限。
        self.max_num_seqs = config.max_num_seqs 

        # 本轮prefill的token总量
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size

        # 有待学习
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)

        # deque是双端队列，可以方便地从头部、尾部加入或取出元素(deque[Sequence]是类型提示)
        self.waiting: deque[Sequence] = deque()
        # running 并不意味着这些请求正在 GPU 上执行。而是这些请求已经进入运行阶段，具备继续 Decode 的条件，正在等待调度。
        self.running: deque[Sequence] = deque()

    def is_finished(self):
        # Python 可以对队列、列表等对象判断真假，空队列就是False 非空队列就是True
        # 等待队列和运行队列都为空，才算全部完成。
        return not self.waiting and not self.running

    # 把请求追加到waiting队列中
    def add(self, seq: Sequence):
        self.waiting.append(seq)


    # schdule函数返回元组([Sequence],bool),注意元组和列表一样可以包含多个元素，只是它不可被修改
    def schedule(self) -> tuple[list[Sequence], bool]:

        scheduled_seqs = [] #存放本轮被 Scheduler 选中的 Sequence 对象。

        # 本轮已经安排给模型计算的 token 总数。每次进入 schedule()，它都从 0 开始
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0] #取得等待队列中的第一个请求
            
            # remaining表示本轮剩余的token处理数量
            remaining = self.max_num_batched_tokens - num_batched_tokens

            if remaining == 0:
                break
            # 如果当前请求没有拿到任何KV块的编号
            if not seq.block_table: 
                # can_allocate(seq) 会去全局缓存里查，看有没有其他请求算过相同的前缀。查到了就可以复用
                num_cached_blocks = self.block_manager.can_allocate(seq) 
                if num_cached_blocks == -1:
                    break
                # num_tokens计算的是扣除可复用的缓存之后，本轮还差多少个 token 要处理。
                num_tokens = seq.num_tokens - num_cached_blocks * self.block_size

            # 如果有缓存，就减去有缓存的，计算剩下多少token需要处理
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            # TODO:目前该版本只能允许每批次的第一个请求使用Chunked Prefill
            if remaining < num_tokens and scheduled_seqs: 
                break
            if not seq.block_table:
                self.block_manager.allocate(seq, num_cached_blocks)

            # 当前这一条请求分到多少能处理的Token
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens

            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                # 进入 running 不等于请求已经生成完毕，而是说明它的 Prompt 已经完成 Prefill，可以参与后续 Decode。
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        # 在 Decode 阶段，给本轮被调度的 Sequence 准备好存放新 Token 的 KV Cache 空间。
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.running.popleft() # 取出running队列的最左边的请求，准备进行decode

            # 如果空闲池的数量为空
            while not self.block_manager.can_append(seq):
                if self.running:
                    # 如果running队列中有其他请求，那么优先抢占他们
                    self.preempt(self.running.pop())
                else: # 但如果running队列也是空的 抢占自己
                    self.preempt(seq)
                    break
            else:
                seq.num_scheduled_tokens = 1
                seq.is_prefill = False
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False


    # 抢占函数(修改传入请求的参数，设置为WAITING)
    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True # 下次重新调度，需要重新走一遍Prefill阶段，而非Decode阶段
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    # 负责在每轮模型计算结束后，把这一轮的结果写回每条请求(更新状态)
    def postprocess(self, seqs: list[Sequence], token_ids: list[int], is_prefill: bool):
        for seq, token_id in zip(seqs, token_ids):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0

            # 明显如果是decode阶段，is_prefill为False那么不会经过此分支
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue # 本轮 Prefill 只处理了部分上下文，跳过本轮采样结果，后续继续处理剩余 token

            seq.append_token(token_id)

            # 判断请求是否结束:采样到EOS或者是达到了最大的生成长度
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
