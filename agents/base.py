# ============================================================
# Agent 基类
# ============================================================
"""
所有 Agent 的抽象基类，定义统一接口。
"""

from __future__ import annotations

import abc
import time
from typing import Any, Generic, TypeVar

from loguru import logger

from models.schemas import AgentState

T = TypeVar("T")


class BaseAgent(abc.ABC, Generic[T]):
    """
    Agent 抽象基类。

    每个 Agent 必须实现:
    - name: Agent 名称
    - description: Agent 功能描述
    - run(state): 执行逻辑，接收 AgentState 并返回处理后的状态
    """

    def __init__(self):
        self._start_time: float = 0.0
        self._end_time: float = 0.0

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Agent 名称"""
        ...

    @property
    @abc.abstractmethod
    def description(self) -> str:
        """Agent 功能描述"""
        ...

    @abc.abstractmethod
    def run(self, state: AgentState) -> AgentState:
        """
        执行 Agent 逻辑。

        Args:
            state: 当前 Agent 状态

        Returns:
            更新后的 Agent 状态
        """
        ...

    def execute(self, state: AgentState) -> AgentState:
        """
        带日志和计时包装的执行入口。

        Args:
            state: 当前 Agent 状态

        Returns:
            更新后的 Agent 状态
        """
        self._start_time = time.time()
        logger.info(f"[{self.name}] 开始执行...")

        try:
            state.current_step = self.name
            result = self.run(state)
            self._end_time = time.time()
            elapsed = self._end_time - self._start_time
            logger.info(f"[{self.name}] 执行完成，耗时 {elapsed:.2f}s")
            return result

        except Exception as e:
            self._end_time = time.time()
            elapsed = self._end_time - self._start_time
            logger.error(f"[{self.name}] 执行失败，耗时 {elapsed:.2f}s，错误: {e}")
            state.error = f"[{self.name}] {str(e)}"
            return state

    @property
    def elapsed_time(self) -> float:
        """获取执行耗时"""
        if self._end_time > 0:
            return self._end_time - self._start_time
        return 0.0

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name={self.name})>"
