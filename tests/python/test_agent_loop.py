"""Tests for the ReAct agent loop.

These tests verify that the agent correctly routes questions to tools,
handles step budgets, synthesizes answers from tool results, and supports
parallel tool calls.
"""

from __future__ import annotations

import unittest

from ultron_core.agent_loop import (
    ReActAgent,
    ReActConfig,
    ReActResult,
    ReActStep,
    ReActToolCall,
    ReActToolResult,
    run_react_agent,
)


class ReActConfigTests(unittest.TestCase):
    """Tests for ReActConfig defaults."""

    def test_defaults(self):
        config = ReActConfig()
        self.assertEqual(config.max_steps, 10)
        self.assertTrue(config.stop_on_answer)
        self.assertTrue(config.parallel_tool_calls)

    def test_parallel_can_be_disabled(self):
        config = ReActConfig(parallel_tool_calls=False)
        self.assertFalse(config.parallel_tool_calls)


class ReActToolCallTests(unittest.TestCase):
    """Tests for ReActToolCall dataclass."""

    def test_creation(self):
        call = ReActToolCall(
            tool_name="math_solver",
            arguments={"operation": "evaluate", "expression": "2+2"},
        )
        self.assertEqual(call.tool_name, "math_solver")
        self.assertEqual(call.arguments["expression"], "2+2")


class ReActToolResultTests(unittest.TestCase):
    """Tests for ReActToolResult dataclass."""

    def test_creation(self):
        result = ReActToolResult(
            tool_name="math_solver",
            arguments={"operation": "evaluate", "expression": "2+2"},
            result={"answer": "4"},
            observation="Tool math_solver returned:\n  answer: 4",
            succeeded=True,
        )
        self.assertEqual(result.tool_name, "math_solver")
        self.assertTrue(result.succeeded)


class ReActStepTests(unittest.TestCase):
    """Tests for ReActStep dataclass."""

    def test_step_creation(self):
        call = ReActToolCall(
            tool_name="math_solver",
            arguments={"operation": "evaluate", "expression": "2+2"},
        )
        result = ReActToolResult(
            tool_name="math_solver",
            arguments={"operation": "evaluate", "expression": "2+2"},
            result={"answer": "4"},
            observation="Tool math_solver returned:\n  answer: 4",
            succeeded=True,
        )
        step = ReActStep(
            step=1,
            thought="thinking",
            tool_calls=[call],
            tool_results=[result],
            observation="Tool math_solver returned:\n  answer: 4",
            is_final=False,
            duration_seconds=0.5,
        )
        self.assertEqual(step.step, 1)
        self.assertEqual(len(step.tool_calls), 1)
        self.assertEqual(step.tool_calls[0].tool_name, "math_solver")
        self.assertFalse(step.is_final)


class ReActResultTests(unittest.TestCase):
    """Tests for ReActResult dataclass."""

    def test_result_creation(self):
        result = ReActResult(
            answer="42",
            steps=[],
            total_steps=0,
            total_duration_seconds=1.0,
            tools_used=["math_solver"],
        )
        self.assertEqual(result.answer, "42")
        self.assertEqual(result.total_steps, 0)
        self.assertIn("math_solver", result.tools_used)


class ReActAgentRoutingTests(unittest.TestCase):
    """Tests that the agent routes questions to the right tools."""

    def test_math_question_routes_to_math_solver(self):
        result = run_react_agent("What is 2 + 3 * 4?", max_steps=5)
        self.assertEqual(result.total_steps, 1)
        self.assertIn("math_solver", result.tools_used)
        self.assertIn("14", result.answer)

    def test_science_question_routes_to_science_solver(self):
        result = run_react_agent(
            "What is the kinetic energy of a 2kg mass moving at 3m/s?",
            max_steps=5,
        )
        self.assertIn("science_solve", result.tools_used)
        self.assertIn("9 J", result.answer)

    def test_code_question_routes_to_code_exec(self):
        result = run_react_agent("python print(42)", max_steps=5)
        self.assertIn("code_exec", result.tools_used)

    def test_no_relevant_tool_returns_best_answer(self):
        result = run_react_agent("hello there how are you", max_steps=3)
        # No tool matches; agent should still return a result
        self.assertIsInstance(result, ReActResult)
        self.assertGreaterEqual(result.total_steps, 1)


class ReActAgentParallelTests(unittest.TestCase):
    """Tests for parallel tool call support."""

    def test_parallel_config_flag(self):
        agent = ReActAgent(ReActConfig(parallel_tool_calls=False))
        self.assertFalse(agent.config.parallel_tool_calls)

    def test_math_and_science_can_run_parallel(self):
        # A question touching both math and science should select both tools.
        calls = ReActAgent()._select_tools(
            "What is the kinetic energy of a 2kg mass at 3m/s and 2+3*4?"
        )
        tool_names = {c.tool_name for c in calls}
        self.assertIn("science_solve", tool_names)
        self.assertIn("math_solver", tool_names)

    def test_same_tool_different_args_is_independent(self):
        agent = ReActAgent()
        call_a = ReActToolCall(
            tool_name="math_solver",
            arguments={"operation": "evaluate", "expression": "2+2"},
        )
        call_b = ReActToolCall(
            tool_name="math_solver",
            arguments={"operation": "evaluate", "expression": "3+3"},
        )
        self.assertTrue(agent._tools_independent(call_a, call_b))

    def test_assess_source_depends_on_web_research(self):
        agent = ReActAgent()
        call_a = ReActToolCall(
            tool_name="web_research",
            arguments={"url": "https://pypi.org"},
        )
        call_b = ReActToolCall(
            tool_name="assess_source",
            arguments={"url": "https://pypi.org"},
        )
        self.assertFalse(agent._tools_independent(call_a, call_b))

    def test_different_tools_are_independent(self):
        agent = ReActAgent()
        call_a = ReActToolCall(
            tool_name="math_solver",
            arguments={"operation": "evaluate", "expression": "2+2"},
        )
        call_b = ReActToolCall(
            tool_name="web_search",
            arguments={"query": "python"},
        )
        self.assertTrue(agent._tools_independent(call_a, call_b))

    def test_parallel_and_sequential_produce_results(self):
        agent = ReActAgent()
        calls = [
            ReActToolCall(
                tool_name="math_solver",
                arguments={"operation": "evaluate", "expression": "2+2"},
            ),
            ReActToolCall(
                tool_name="code_exec",
                arguments={"code": "print(42)"},
            ),
        ]
        parallel_results = agent._call_tools_parallel(calls)
        sequential_results = agent._call_tools_sequential(calls)
        self.assertEqual(len(parallel_results), 2)
        self.assertEqual(len(sequential_results), 2)
        # Both should succeed
        self.assertTrue(all(r.succeeded for r in parallel_results))
        self.assertTrue(all(r.succeeded for r in sequential_results))


class ReActAgentBudgetTests(unittest.TestCase):
    """Tests for step budget enforcement."""

    def test_max_steps_respected(self):
        agent = ReActAgent(ReActConfig(max_steps=2))
        result = agent.run("What is 2 + 3 * 4?")
        self.assertLessEqual(result.total_steps, 2)

    def test_stop_on_answer_stops_early(self):
        agent = ReActAgent(ReActConfig(max_steps=10, stop_on_answer=True))
        result = agent.run("What is 2 + 3 * 4?")
        # Math question should be answered in 1 step
        self.assertEqual(result.total_steps, 1)


class ReActAgentFailedToolTests(unittest.TestCase):
    """Tests for handling failed tools."""

    def test_failed_tool_not_retried(self):
        # web_research is disabled without enabled=True, so it will fail.
        # The agent should not retry it.
        result = run_react_agent("https://pypi.org", max_steps=5)
        self.assertIn("web_research", result.tools_used)
        # Should not loop forever on the failed tool
        self.assertLessEqual(result.total_steps, 5)


class RunReactAgentConvenienceTests(unittest.TestCase):
    """Tests for the run_react_agent convenience function."""

    def test_returns_react_result(self):
        result = run_react_agent("What is 2 + 2?")
        self.assertIsInstance(result, ReActResult)
        self.assertIsInstance(result.answer, str)
        self.assertIsInstance(result.steps, list)
        self.assertIsInstance(result.tools_used, list)


if __name__ == "__main__":
    unittest.main()
