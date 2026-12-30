from copy import copy
from enum import Enum, auto
from itertools import count

from nanovllm.sampling_params import SamplingParams

# 继承自枚举类型，
class SequenceStatus(Enum):
    # auto() 是 Enum 提供的一个辅助函数，它的作用是自动为枚举成员分配递增的整数值（默认从 1 开始）
    WAITING = auto() # 默认设置为1
    RUNNING = auto() # 默认设置为2
    FINISHED = auto()# 默认设置为3

# 一个正在等待模型生成结果的请求对象。
class Sequence:
    block_size = 256
    # Python 标准库 itertools 中的一个函数，用于创建一个无限的迭代器，默认从 0 开始，步长为 1。
    counter = count() #每次调用 next(counter)，它就会在内部状态中加上步长，并返回当前值。

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)        #请求的token_ids，假设A请求为[11,22,33]，会不断变化
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)   # 这条请求总共有多少个 token(会随着prefill或者decode进行改变)
        self.num_prompt_tokens = len(token_ids) # 记录最初的输入长度3(永远不会改变)
        self.num_cached_tokens = 0              # 这条请求已经有多少个 token 的 K/V 可用
        self.num_scheduled_tokens = 0           # 本轮给这条请求安排多少个 token(schedule有安排之意)
        self.is_prefill = True
        self.block_table = []                   # 每条请求维护自己的 KV 缓存块编号列表，默认为空
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos


    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    @property
    # 这条请求当前的 token，所需要block的数量(向上取整计算)
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    # 该请求最后一个block里有几个 token
    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size


    # 返回的是列表切片，[包含一个block_size的tokenid]
    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state)

    def __setstate__(self, state):
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.num_scheduled_tokens, self.block_table, last_state = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
