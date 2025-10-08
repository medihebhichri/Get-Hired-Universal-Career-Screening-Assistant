"""
Base Agent Class - Foundation for all AI agents
Path: src/agents/base_agent.py
"""

import uuid
import time
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, List
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class AgentResult:
    """Standard result format for all agents"""
    success: bool
    data: Dict[str, Any]
    confidence_score: float = 0.0
    processing_time: float = 0.0
    error_message: str = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        result = {
            'success': self.success,
            'data': self.data,
            'confidence_score': self.confidence_score,
            'processing_time': self.processing_time,
            'error_message': self.error_message,
            'warnings': self.warnings,
            'metadata': self.metadata,
            'timestamp': self.timestamp.isoformat()
        }
        return result


class BaseAgent(ABC):
    """Base class for all AI agents in the system"""

    def __init__(self, agent_name: str, max_concurrent_tasks: int = 3):
        self.agent_name = agent_name
        self.agent_id = str(uuid.uuid4())
        self.max_concurrent_tasks = max_concurrent_tasks

        # Agent state
        self.is_enabled = True

        # Performance metrics
        self.total_tasks = 0
        self.successful_tasks = 0
        self.failed_tasks = 0
        self.total_processing_time = 0.0

        logger.info(f"Initialized agent: {self.agent_name} (ID: {self.agent_id})")

    @abstractmethod
    async def execute_task(self, task_data: Dict[str, Any]) -> AgentResult:
        """Execute a specific task - must be implemented by subclasses"""
        pass

    def create_success_result(self, data: Dict[str, Any], confidence_score: float = 1.0,
                              warnings: List[str] = None, metadata: Dict[str, Any] = None) -> AgentResult:
        """Helper to create successful result"""
        return AgentResult(
            success=True,
            data=data,
            confidence_score=confidence_score,
            warnings=warnings or [],
            metadata=metadata or {"agent": self.agent_name}
        )

    def create_error_result(self, error_message: str, data: Dict[str, Any] = None,
                            metadata: Dict[str, Any] = None) -> AgentResult:
        """Helper to create error result"""
        return AgentResult(
            success=False,
            data=data or {},
            confidence_score=0.0,
            error_message=error_message,
            metadata=metadata or {"agent": self.agent_name}
        )

    def update_metrics(self, success: bool, processing_time: float):
        """Update performance metrics"""
        self.total_tasks += 1
        self.total_processing_time += processing_time

        if success:
            self.successful_tasks += 1
        else:
            self.failed_tasks += 1

    def get_performance_stats(self) -> Dict[str, Any]:
        """Get agent performance statistics"""
        success_rate = (self.successful_tasks / max(self.total_tasks, 1)) * 100
        avg_processing_time = self.total_processing_time / max(self.total_tasks, 1)

        return {
            "agent_name": self.agent_name,
            "agent_id": self.agent_id,
            "total_tasks": self.total_tasks,
            "successful_tasks": self.successful_tasks,
            "failed_tasks": self.failed_tasks,
            "success_rate": success_rate,
            "total_processing_time": self.total_processing_time,
            "average_processing_time": avg_processing_time,
            "is_enabled": self.is_enabled
        }

    def enable(self):
        """Enable the agent"""
        self.is_enabled = True
        logger.info(f"Agent {self.agent_name} enabled")

    def disable(self):
        """Disable the agent"""
        self.is_enabled = False
        logger.info(f"Agent {self.agent_name} disabled")

    def log_info(self, message: str, **kwargs):
        """Log info message with agent context"""
        logger.info(f"[{self.agent_name}] {message}", extra=kwargs)

    def log_warning(self, message: str, **kwargs):
        """Log warning message with agent context"""
        logger.warning(f"[{self.agent_name}] {message}", extra=kwargs)

    def log_error(self, message: str, **kwargs):
        """Log error message with agent context"""
        logger.error(f"[{self.agent_name}] {message}", extra=kwargs)