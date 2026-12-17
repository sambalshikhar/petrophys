"""The repository's check scripts pass: input validation, diagnostic plots,
declared function parameters and saved notebook outputs."""

import os
import subprocess
import sys
import unittest

from _support import ROOT, SRC

SCRIPTS = [
    "check_input_validation.py",
    "check_diagnostic_plots.py",
    "check_function_schema.py",
    "check_notebook_outputs.py",
]


class CheckScriptTests(unittest.TestCase):
    def test_scripts_pass(self):
        env = dict(os.environ, MPLBACKEND="Agg", PYTHONIOENCODING="utf-8")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC), env.get("PYTHONPATH")]))
        for script in SCRIPTS:
            with self.subTest(script=script):
                done = subprocess.run([sys.executable, str(ROOT / "scripts" / script)], cwd=ROOT, env=env,
                                      capture_output=True, text=True, encoding="utf-8", errors="replace")
                output = (done.stdout + done.stderr).strip().splitlines()
                self.assertEqual(done.returncode, 0, f"{script} failed:\n" + "\n".join(output[-40:]))



class AskedInputTests(unittest.TestCase):
    def test_every_message_that_asks_for_an_input_names_it(self):
        """A message that asks its caller for an input by name (``pass density_curve=``) is an Advice carrying that
        input, so a caller never reads the name from the sentence (petrophys._internal.advice.unwrapped_asks)."""
        from petrophys._internal.advice import unwrapped_asks

        self.assertEqual(unwrapped_asks(), [])

if __name__ == "__main__":
    unittest.main()
