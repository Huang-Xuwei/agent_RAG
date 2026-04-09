"""文本向量化服务 - 支持密集向量和稀疏向量（BM25）"""
import os
import re
import math
import hashlib
import time
import requests
from collections import Counter
from dotenv import load_dotenv

load_dotenv()


class EmbeddingService:
    """文本向量化服务 - 支持密集向量和稀疏向量"""

    def __init__(self):
        self.base_url = os.getenv("EMBEDDING_BASE_URL") or os.getenv("BASE_URL")
        self.embedder = os.getenv("EMBEDDING_MODEL") or os.getenv("EMBEDDER")
        self.api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("ARK_API_KEY")
        self.local_embed_dim = int(os.getenv("EMBEDDING_DIM", "2560"))
        self.remote_batch_size = max(1, int(os.getenv("EMBEDDING_BATCH_SIZE", "10")))
        self.remote_max_retries = max(1, int(os.getenv("EMBEDDING_MAX_RETRIES", "3")))
        self.allow_local_fallback = os.getenv("ALLOW_LOCAL_EMBED_FALLBACK", "true").lower() != "false"
        
        # BM25 参数
        self.k1 = 1.5  # 词频饱和参数
        self.b = 0.75  # 文档长度归一化参数
        
        # 词汇表（用于将词映射到稀疏向量索引）
        self._vocab = {}
        self._vocab_counter = 0
        
        # 文档频率统计（用于 IDF 计算）
        self._doc_freq = Counter()
        self._total_docs = 0
        self._avg_doc_len = 0

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """
        调用嵌入 API 生成密集向量
        :param texts: 待转换的文本列表（支持批量）
        :return: 向量列表
        """
        if not self.base_url or not self.embedder or not self.api_key or self.embedder == "local-hash-embedding":
            return self.get_local_embeddings(texts)

        try:
            vectors: list[list[float]] = []
            for start in range(0, len(texts), self.remote_batch_size):
                batch = texts[start:start + self.remote_batch_size]
                vectors.extend(self._request_remote_embeddings(batch))
            return vectors
        except Exception as e:
            if self.allow_local_fallback:
                return self.get_local_embeddings(texts)
            raise Exception(f"嵌入 API 调用失败: {str(e)}")

    def _request_remote_embeddings(self, texts: list[str]) -> list[list[float]]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.embedder,
            "input": texts,
            "encoding_format": "float"
        }
        if os.getenv("EMBEDDING_DIM"):
            data["dimensions"] = self.local_embed_dim

        last_error = None
        for attempt in range(1, self.remote_max_retries + 1):
            try:
                response = requests.post(
                    f"{self.base_url.rstrip('/')}/embeddings",
                    headers=headers,
                    json=data,
                    timeout=60,
                )
                if not response.ok:
                    detail = response.text.strip()
                    if len(detail) > 500:
                        detail = detail[:500] + "..."
                    raise Exception(f"HTTP {response.status_code}: {detail}")

                result = response.json()
                return [item["embedding"] for item in result["data"]]
            except Exception as exc:
                last_error = exc
                if attempt >= self.remote_max_retries:
                    break
                time.sleep(min(2 * attempt, 5))

        raise last_error if last_error else Exception("embedding_request_failed")

    def _token_to_index(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % self.local_embed_dim

    def get_local_embeddings(self, texts: list[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self.local_embed_dim
            tokens = self.tokenize(text)
            if not tokens:
                vectors.append(vector)
                continue

            tf = Counter(tokens)
            for token, freq in tf.items():
                idx = self._token_to_index(token)
                vector[idx] += 1.0 + math.log(freq)

            norm = math.sqrt(sum(value * value for value in vector))
            if norm > 0:
                vector = [value / norm for value in vector]
            vectors.append(vector)
        return vectors

    def tokenize(self, text: str) -> list[str]:
        """
        简单分词器 - 支持中英文混合
        :param text: 输入文本
        :return: 分词结果
        """
        # 中文按字符分割，英文按空格和标点分割
        # 移除标点和特殊字符
        text = text.lower()
        
        tokens = []
        # 匹配中文字符
        chinese_pattern = re.compile(r'[\u4e00-\u9fff]')
        # 匹配英文单词
        english_pattern = re.compile(r'[a-zA-Z]+')
        
        i = 0
        while i < len(text):
            char = text[i]
            if chinese_pattern.match(char):
                # 中文字符单独作为一个 token
                tokens.append(char)
                i += 1
            elif english_pattern.match(char):
                # 英文单词
                match = english_pattern.match(text[i:])
                if match:
                    tokens.append(match.group())
                    i += len(match.group())
            else:
                i += 1
        
        return tokens

    def fit_corpus(self, texts: list[str]):
        """
        拟合语料库，计算 IDF 和平均文档长度
        :param texts: 文档列表
        """
        self._total_docs = len(texts)
        total_len = 0
        
        for text in texts:
            tokens = self.tokenize(text)
            total_len += len(tokens)
            
            # 统计文档频率（每个词在多少文档中出现）
            unique_tokens = set(tokens)
            for token in unique_tokens:
                self._doc_freq[token] += 1
                
                # 建立词汇表
                if token not in self._vocab:
                    self._vocab[token] = self._vocab_counter
                    self._vocab_counter += 1
        
        self._avg_doc_len = total_len / self._total_docs if self._total_docs > 0 else 1

    def get_sparse_embedding(self, text: str) -> dict:
        """
        生成 BM25 稀疏向量
        :param text: 输入文本
        :return: 稀疏向量 {index: value, ...}
        """
        tokens = self.tokenize(text)
        doc_len = len(tokens)
        tf = Counter(tokens)
        
        sparse_vector = {}
        
        for token, freq in tf.items():
            if token not in self._vocab:
                # 新词加入词汇表
                self._vocab[token] = self._vocab_counter
                self._vocab_counter += 1
            
            idx = self._vocab[token]
            
            # 计算 IDF
            df = self._doc_freq.get(token, 0)
            if df == 0:
                # 新词，使用平滑 IDF
                idf = math.log((self._total_docs + 1) / 1)
            else:
                idf = math.log((self._total_docs - df + 0.5) / (df + 0.5) + 1)
            
            # 计算 BM25 分数
            numerator = freq * (self.k1 + 1)
            denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / max(self._avg_doc_len, 1))
            score = idf * numerator / denominator
            
            if score > 0:
                sparse_vector[idx] = float(score)
        
        return sparse_vector

    def get_sparse_embeddings(self, texts: list[str]) -> list[dict]:
        """
        批量生成 BM25 稀疏向量
        :param texts: 文本列表
        :return: 稀疏向量列表
        """
        return [self.get_sparse_embedding(text) for text in texts]

    def get_all_embeddings(self, texts: list[str]) -> tuple[list[list[float]], list[dict]]:
        """
        同时生成密集向量和稀疏向量
        :param texts: 文本列表
        :return: (密集向量列表, 稀疏向量列表)
        """
        dense_embeddings = self.get_embeddings(texts)
        sparse_embeddings = self.get_sparse_embeddings(texts)
        return dense_embeddings, sparse_embeddings
