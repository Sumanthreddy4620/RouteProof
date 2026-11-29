import unittest

from router import choose_route


class RouterTests(unittest.TestCase):
    def test_first_matching_rule_explains_the_route(self):
        cases = [
            ("What is photosynthesis?", ("cheap", "simple_prompt")),
            ("What is a debugger?", ("cheap", "simple_prompt")),
            ("What is a chatbot?", ("cheap", "simple_prompt")),
            ("  " + "a" * 600 + "  ", ("cheap", "simple_prompt")),
            ("a" * 601, ("strong", "long_prompt")),
            ("Please DEBUG this issue. " + "a" * 600, ("strong", "complex_keyword")),
            ("Show a multi-step solution", ("strong", "complex_keyword")),
            ("Implement an algorithm", ("strong", "complex_keyword")),
            ("implement chatbot using langgraph", ("strong", "complex_keyword")),
            ("Build a chat bot using LangGraph", ("strong", "complex_keyword")),
            ("Debug this:\n```python\nx = 1\n```", ("strong", "code_present")),
            ("Example:\n~~~js\nconst x = 1\n~~~", ("strong", "code_present")),
            ("Consider this:\n  async def get_value():\n    return 1", ("strong", "code_present")),
            ("function calculate(x) { return x + 1; }", ("strong", "code_present")),
        ]
        for prompt, expected in cases:
            with self.subTest(prompt=prompt[:80]):
                self.assertEqual(choose_route(prompt), expected)
