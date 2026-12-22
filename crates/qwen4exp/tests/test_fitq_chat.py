"""Render the native template with MiniJinja 3.1 Python bindings."""
import unittest
from pathlib import Path

import minijinja


class FitqChat(unittest.TestCase):
    def test_null_reasoning_content(self):
        source = (Path(__file__).parents[1] / "src/fitq_tokenizer.rs").read_text()
        template = source.split('pub const CHAT: &str = r#"', 1)[1].split('"#;', 1)[0]
        message = dict(role="assistant", content=" answer ")
        missing = minijinja.render_str(template, messages=[message])
        message["reasoning_content"] = None
        self.assertEqual(minijinja.render_str(template, messages=[message]), missing)
        self.assertIn("<think></think>answer", missing)


if __name__ == "__main__":
    unittest.main()
