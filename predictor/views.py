from drf_spectacular.utils import OpenApiExample, extend_schema
from rest_framework import status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView

from .scoring import ModelUnavailable, get_scorer, risk_level
from .serializers import ClientFeaturesSerializer, HealthSerializer, PredictionSerializer


class PredictView(APIView):
    permission_classes = [IsAuthenticated]

    @extend_schema(
        summary="Prédire le risque de défaut d'un client",
        request=ClientFeaturesSerializer,
        responses=PredictionSerializer,
        examples=[
            OpenApiExample(
                "Client à risque élevé",
                value={
                    "LIMIT_BAL": 20000, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 24,
                    "PAY_0": 2, "PAY_2": 2, "PAY_3": -1, "PAY_4": -1, "PAY_5": -2, "PAY_6": -2,
                    "BILL_AMT_MEAN": 3000, "BILL_AMT_TREND": 500, "BILL_AMT_MAX": 5000,
                    "PAY_AMT_MEAN": 200, "PAY_RATIO": 0.067,
                },
                request_only=True,
            ),
        ],
        tags=["Prédiction"],
    )
    def post(self, request):
        serializer = ClientFeaturesSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        try:
            scorer = get_scorer()
        except ModelUnavailable:
            return Response(
                {"error": "Modèle indisponible"}, status=status.HTTP_503_SERVICE_UNAVAILABLE
            )

        score = scorer.score(serializer.validated_data)
        return Response({
            "risk_score": round(score, 4),
            "prediction": "défaut" if score >= scorer.threshold else "sain",
            "threshold": scorer.threshold,
            "risk_level": risk_level(score),
            "requested_by": request.user.username,
        })


class HealthView(APIView):
    permission_classes = [AllowAny]
    authentication_classes = []
    throttle_classes = []  # sondé en continu par l'hébergeur

    @extend_schema(
        summary="Vérifier l'état de l'API", responses=HealthSerializer, tags=["Monitoring"]
    )
    def get(self, request):
        try:
            threshold = get_scorer().threshold
        except ModelUnavailable:
            return Response(
                {"status": "degraded", "model_loaded": False, "threshold": None},
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        return Response({"status": "ok", "model_loaded": True, "threshold": threshold})
