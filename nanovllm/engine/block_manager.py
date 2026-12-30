from collections import deque
import xxhash  # 引入哈希相关包
import numpy as np

from nanovllm.engine.sequence import Sequence


class Block:

    def __init__(self, block_id):
        self.block_id = block_id    #物理 Block 的编号
        self.ref_count = 0          #引用计数(初始化为0要确保它是空闲的，因此不能直接初始化为1)
        self.hash = -1              #该 Block 内容对应的哈希值
        self.token_ids = []         #该 Block 对应的 Token ID 列表

    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


class BlockManager:

    def __init__(self, num_blocks: int, block_size: int):
        self.block_size = block_size
        # blocks列表：获取block实例
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]

        # 根据内容哈希找到对应的 Block
        self.hash_to_block_id: dict[int, int] = dict()

        # 记录当前空闲的 Block ID
        self.free_block_ids: deque[int] = deque(range(num_blocks))

        # 记录当前正在被使用的 Block ID
        self.used_block_ids: set[int] = set()

    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # prefix = -1默认是前面没有第一个块传进来
        h = xxhash.xxh64()
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        h.update(np.array(token_ids).tobytes())
        return h.intdigest()

    # 从空闲池领出一个物理 KV 块，把它标记为正在使用，并返回它的编号。
    def _allocate_block(self) -> int:
        # 取出空闲block列表中的最左边的第一个block_id
        block_id = self.free_block_ids.popleft()
        # 获取对应block_id的block实例 
        block = self.blocks[block_id]
        # 该block的引用计数必须是0，意味着他一定是空闲的
        assert block.ref_count == 0

        # 如果这个 Block 原来保存过某个缓存结果，就删除它在哈希表中的映射。
        # 因为取出来的这个块，将存放新的内容，需要清除旧的哈希
        if block.hash != -1 and self.hash_to_block_id.get(block.hash) == block_id:
            del self.hash_to_block_id[block.hash]
        block.reset()
        self.used_block_ids.add(block_id)
        return block_id

    # 将引用计数=0的block移出使用池，放入空闲池里
    def _deallocate_block(self, block_id: int):
        assert self.blocks[block_id].ref_count == 0
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)


    # can_allocate() 返回的是能找到的全局缓存前缀块数量
    def can_allocate(self, seq: Sequence) -> int:
        h = -1
        num_cached_blocks = 0

        # 本次请求需要从空闲 Block 池中取出的 Block 数量。
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id.get(h, -1)
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                break
            num_cached_blocks += 1

            # 命中已分配的块时，可以直接共享，少从空闲池取一块。
            # 命中空闲块时，仍可复用旧 K/V，但需要先从空闲池取出该块。
            if block_id in self.used_block_ids:
                num_new_blocks -= 1
        if len(self.free_block_ids) < num_new_blocks:
            return -1
        return num_cached_blocks

    # 在 Prefill 前，从现有的 KV Cache 块池里，为一条块表为空的请求建立整张 block_table
    def allocate(self, seq: Sequence, num_cached_blocks: int):
        # 断言block_table必须为空
        assert not seq.block_table
        h = -1

        # 该循环负责对可复用缓存的block追加到block_table
        for i in range(num_cached_blocks):
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block_id = self.hash_to_block_id[h]
            block = self.blocks[block_id]

            # 如果block正在被使用，那么引用计数加一
            if block_id in self.used_block_ids:
                block.ref_count += 1
            
            # block没被使用,其一定在空闲池里，从中取出来，引用为1，并在使用池里加进去
            else:
                block.ref_count = 1
                self.free_block_ids.remove(block_id)
                self.used_block_ids.add(block_id)
            seq.block_table.append(block_id)

        # 该for循环负责给未命中缓存的部分 分配新的block
        for i in range(num_cached_blocks, seq.num_blocks):
            seq.block_table.append(self._allocate_block())
        seq.num_cached_tokens = num_cached_blocks * self.block_size


    # 归还一条请求当前持有的 KV 块引用，并清空该请求的缓存记录
    def deallocate(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            block.ref_count -= 1
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    # 检查这条请求本轮是否有空间写入 K/V
    # 要点：只有每个块的第一个请求说明要使用新的块，因为0是不需要，其他的已经有了未占满的块了。
    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)
        # True -> 空闲池的数量≥1 -> 至少有一个空闲块可以使用
        # False -> 空闲池的数量为0 -> 空闲池为空


    # 需要新块时领出一块，把编号追加到 seq.block_table
    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self._allocate_block())

   
    def hash_blocks(self, seq: Sequence):
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size

        # 向下取整如果start = end那么就说明这个block未充满block_size后续还会再填入
        # 只给完整的block计算哈希
        if start == end: return

        # 从前一个 Block 接着算哈希值
        h = self.blocks[seq.block_table[start - 1]].hash if start > 0 else -1
        for i in range(start, end):
            block = self.blocks[seq.block_table[i]]
            token_ids = seq.block(i)
            h = self.compute_hash(token_ids, h)
            block.update(h, token_ids)
            self.hash_to_block_id[h] = block.block_id
