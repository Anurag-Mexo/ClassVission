import unittest

from app.services.store import EdgeStore


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.store = EdgeStore(db_path=":memory:", demo_mode=True, seed=20261226)

    def tearDown(self) -> None:
        self.store.close()

    def test_demo_seed_idempotent(self) -> None:
        counts_1 = self.store.table_counts()
        self.assertEqual(counts_1["users"], 4)
        self.assertEqual(counts_1["classrooms"], 4)
        self.assertEqual(counts_1["cameras"], 4)
        self.assertEqual(counts_1["sessions"], 4)
        self.assertEqual(counts_1["observations"], 32)

        counts_2 = self.store.seed_demo_data(force_reset=False)
        self.assertEqual(counts_1, counts_2)

    def test_auth_and_password_change(self) -> None:
        user = self.store.authenticate_user("teacher@classvision.local", "TeacherDemo!2026")
        self.assertIsNotNone(user)
        assert user is not None
        self.assertTrue(user.must_change_password)
        self.assertFalse(self.store.change_password(user.id, "wrong", "NewStrongPass!2026"))
        self.assertTrue(self.store.change_password(user.id, "TeacherDemo!2026", "NewStrongPass!2026"))
        self.assertIsNone(self.store.authenticate_user("teacher@classvision.local", "TeacherDemo!2026"))
        updated = self.store.authenticate_user("teacher@classvision.local", "NewStrongPass!2026")
        self.assertIsNotNone(updated)
        assert updated is not None
        self.assertFalse(updated.must_change_password)

    def test_simulate_and_acknowledge_alert(self) -> None:
        obs, _ = self.store.simulate_observations(classroom_id=1, count=3, scenario="noisy")
        self.assertEqual(len(obs), 3)
        open_alerts = self.store.list_alerts(only_open=True)
        self.assertGreaterEqual(len(open_alerts), 1)
        first = open_alerts[0]
        assert first.id is not None
        acked = self.store.acknowledge_alert(first.id, "admin@classvision.local")
        self.assertIsNotNone(acked)
        assert acked is not None
        self.assertTrue(acked.acknowledged)
        self.assertEqual(acked.acknowledged_by, "admin@classvision.local")

    def test_dashboard_summary(self) -> None:
        summary = self.store.get_dashboard_summary()
        self.assertTrue(summary.demo_mode)
        self.assertEqual(summary.total_classrooms, 4)
        self.assertEqual(len(summary.classrooms), 4)
        self.assertGreater(summary.total_students_detected, 0)


if __name__ == "__main__":
    unittest.main()
