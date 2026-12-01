import tempfile
import unittest
from pathlib import Path

from cleave_ctx import Cleave


class TestCleavePythonSDK(unittest.TestCase):
    def test_locate_context_search_impact_and_incremental_update(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cleave_py_sdk_") as tmp:
            root = Path(tmp)
            (root / "src").mkdir()
            (root / "src" / "auth.py").write_text(
                "def verify_jwt_token(token: str) -> bool:\n"
                "    return token.startswith('Bearer ')\n"
            )
            (root / "src" / "routes.py").write_text(
                "from src.auth import verify_jwt_token\n\n"
                "def handle_login(req):\n"
                "    return verify_jwt_token(req)\n"
            )

            with Cleave(root) as ctx:
                files = ctx.locate("verify_jwt_token", limit=5)
                self.assertTrue(files)
                self.assertEqual(files[0].path, "src/auth.py")

                bundle = ctx.context("verify_jwt_token", budget=2400, depth=2)
                self.assertIn("verify_jwt_token", bundle.text)
                self.assertTrue(bundle.focus)
                self.assertGreater(bundle.stats.delivered_chars, 0)

                hits = ctx.search("handle_login", limit=5)
                self.assertTrue(any(h["hit"]["node"]["name"] == "handle_login" for h in hits))

                impact = ctx.impact("verify_jwt_token", depth=2, limit=10)
                self.assertIn("target", impact)

                (root / "src" / "billing.py").write_text(
                    "def calculate_invoice_tax(amount: float) -> float:\n"
                    "    return amount * 0.08\n"
                )
                upd = ctx.update_files(["src/billing.py"])
                self.assertEqual(upd.updated, ["src/billing.py"])

                files2 = ctx.locate("calculate_invoice_tax", limit=5)
                self.assertEqual(files2[0].path, "src/billing.py")

                reports = ctx.reindex()
                self.assertEqual(len(reports), 1)
                self.assertEqual(reports[0].total_files, 3)


if __name__ == "__main__":
    unittest.main()
