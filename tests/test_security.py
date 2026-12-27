import time
import unittest

from app.core.security import hash_password, issue_token, verify_password, verify_token


class SecurityTests(unittest.TestCase):
    def test_password_hash_and_verify(self) -> None:
        encoded = hash_password("StrongPass!2026")
        self.assertTrue(encoded.startswith("pbkdf2_sha256$"))
        self.assertTrue(verify_password("StrongPass!2026", encoded))
        self.assertFalse(verify_password("WrongPass!2026", encoded))
        self.assertFalse(verify_password("StrongPass!2026", "malformed-hash"))

    def test_token_issue_verify_and_expiry(self) -> None:
        secret = "unit-test-secret-key"
        token, exp = issue_token({"sub": "1", "role": "admin"}, secret=secret, ttl_seconds=60)
        self.assertGreater(exp, int(time.time()))
        claims = verify_token(token, secret=secret)
        self.assertIsNotNone(claims)
        assert claims is not None
        self.assertEqual(claims["sub"], "1")
        self.assertEqual(claims["role"], "admin")
        self.assertIsNone(verify_token(token, secret="wrong-secret"))

        expired, _ = issue_token({"sub": "1"}, secret=secret, ttl_seconds=-5)
        self.assertIsNone(verify_token(expired, secret=secret))


if __name__ == "__main__":
    unittest.main()
