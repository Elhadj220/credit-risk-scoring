from unittest import mock

from django.contrib.auth.models import User
from django.core.cache import cache
from django.test import SimpleTestCase, TestCase, override_settings
from rest_framework.test import APIClient

from predictor.scoring import ModelUnavailable, get_scorer, risk_level
from predictor.serializers import ClientFeaturesSerializer
from src.features.schema import FEATURES

VALID_PAYLOAD = {
    "LIMIT_BAL": 50000, "SEX": 1, "EDUCATION": 2, "MARRIAGE": 2, "AGE": 35,
    "PAY_0": -1, "PAY_2": -1, "PAY_3": -1, "PAY_4": -1, "PAY_5": -1, "PAY_6": -1,
    "BILL_AMT_MEAN": 10000, "BILL_AMT_TREND": -1000, "BILL_AMT_MAX": 20000,
    "PAY_AMT_MEAN": 5000, "PAY_RATIO": 0.5,
}
LATE_PAYER = {**VALID_PAYLOAD, "LIMIT_BAL": 20000, "PAY_0": 3, "PAY_2": 3, "PAY_3": 2, "PAY_4": 2}


class PredictAPITest(TestCase):

    def setUp(self):
        cache.clear()
        self.client = APIClient()
        self.user = User.objects.create_user(username="testuser", password="testpass123")

    def predict(self, payload):
        self.client.force_authenticate(self.user)
        return self.client.post("/api/predict/", payload, format="json")

    def test_predict_without_auth_returns_401(self):
        response = self.client.post("/api/predict/", VALID_PAYLOAD, format="json")
        self.assertEqual(response.status_code, 401)

    def test_full_jwt_flow(self):
        tokens = self.client.post(
            "/api/token/", {"username": "testuser", "password": "testpass123"}, format="json"
        ).data
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {tokens['access']}")
        response = self.client.post("/api/predict/", VALID_PAYLOAD, format="json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["requested_by"], "testuser")

    def test_score_is_a_probability_consistent_with_decision(self):
        for payload in (VALID_PAYLOAD, LATE_PAYER):
            data = self.predict(payload).data
            self.assertTrue(0 <= data["risk_score"] <= 1)
            expected = "défaut" if data["risk_score"] >= data["threshold"] else "sain"
            self.assertEqual(data["prediction"], expected)

    def test_late_payer_scores_higher(self):
        self.assertGreater(
            self.predict(LATE_PAYER).data["risk_score"],
            self.predict(VALID_PAYLOAD).data["risk_score"],
        )

    def test_key_order_does_not_change_score(self):
        reordered = dict(reversed(VALID_PAYLOAD.items()))
        self.assertEqual(
            self.predict(VALID_PAYLOAD).data["risk_score"], self.predict(reordered).data["risk_score"]
        )

    def test_missing_features_are_named(self):
        response = self.predict({"LIMIT_BAL": 50000})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(set(response.data), set(FEATURES) - {"LIMIT_BAL"})

    def test_invalid_values_rejected(self):
        for field, value in (("AGE", "abc"), ("PAY_0", 99), ("SEX", 3), ("BILL_AMT_MAX", 1)):
            with self.subTest(field=field):
                response = self.predict({**VALID_PAYLOAD, field: value})
                self.assertEqual(response.status_code, 400)
                self.assertIn(field, response.data)

    def test_missing_model_returns_503(self):
        with mock.patch("predictor.views.get_scorer", side_effect=ModelUnavailable):
            self.assertEqual(self.predict(VALID_PAYLOAD).status_code, 503)
            self.assertEqual(self.client.get("/api/health/").status_code, 503)

    def test_health_is_public_and_not_throttled(self):
        codes = {self.client.get("/api/health/").status_code for _ in range(15)}
        self.assertEqual(codes, {200})

    def test_openapi_schema(self):
        self.assertEqual(self.client.get("/api/schema/").status_code, 200)


class ContractTest(SimpleTestCase):

    def test_api_and_model_share_the_same_features(self):
        self.assertEqual(list(ClientFeaturesSerializer().fields), FEATURES)
        self.assertEqual(list(get_scorer().pipeline.feature_names_in_), FEATURES)

    def test_risk_level_boundaries(self):
        self.assertEqual([risk_level(s) for s in (0.3, 0.31, 0.6, 0.61)],
                         ["faible", "moyen", "moyen", "élevé"])


@override_settings(DEMO_ENABLED=True)
class DemoAccessTest(TestCase):

    def setUp(self):
        cache.clear()
        self.client = APIClient()

    def open_demo(self):
        return self.client.post("/api/token/demo/")

    def test_disabled_by_default(self):
        with override_settings(DEMO_ENABLED=False):
            self.assertEqual(self.open_demo().status_code, 404)
        self.assertFalse(User.objects.exists())

    def test_demo_session_can_predict_and_be_renewed(self):
        self.open_demo()
        tokens = self.open_demo().data  # le second visiteur réutilise le même compte
        self.assertEqual(User.objects.count(), 1)
        renewed = self.client.post(
            "/api/token/refresh/", {"refresh": tokens["refresh"]}, format="json"
        ).data
        self.client.credentials(HTTP_AUTHORIZATION=f"Bearer {renewed['access']}")
        response = self.client.post("/api/predict/", VALID_PAYLOAD, format="json")
        self.assertEqual(response.status_code, 200)

    def test_demo_account_has_no_password_and_no_admin_rights(self):
        self.open_demo()
        user = User.objects.get()
        self.assertFalse(user.is_staff or user.is_superuser or user.has_usable_password())
        for password in ("", "!"):
            self.assertFalse(self.client.login(username=user.username, password=password))

    def test_never_opens_a_real_account(self):
        for fields in ({"password": "Motdepasse-reel-1"}, {"is_staff": True}, {"is_superuser": True}, {"is_active": False}):
            with self.subTest(fields=fields):
                User.objects.all().delete()
                User.objects.create_user("visiteur-demo", **fields)
                self.assertEqual(self.open_demo().status_code, 404)
