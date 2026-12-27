from rest_framework import serializers


def _repayment_status():
    return serializers.IntegerField(
        min_value=-2, max_value=8,
        help_text="-2 : pas de consommation, -1 : payé, 0 : crédit renouvelable, n : n mois de retard",
    )


class ClientFeaturesSerializer(serializers.Serializer):
    LIMIT_BAL = serializers.FloatField(min_value=1, help_text="Limite de crédit")
    SEX = serializers.IntegerField(min_value=1, max_value=2, help_text="1 : homme, 2 : femme")
    EDUCATION = serializers.IntegerField(
        min_value=1, max_value=4, help_text="1 : master et plus, 2 : université, 3 : lycée, 4 : autre"
    )
    MARRIAGE = serializers.IntegerField(
        min_value=1, max_value=3, help_text="1 : marié, 2 : célibataire, 3 : autre"
    )
    AGE = serializers.IntegerField(min_value=18, max_value=120)
    PAY_0 = _repayment_status()
    PAY_2 = _repayment_status()
    PAY_3 = _repayment_status()
    PAY_4 = _repayment_status()
    PAY_5 = _repayment_status()
    PAY_6 = _repayment_status()
    BILL_AMT_MEAN = serializers.FloatField(help_text="Solde moyen sur 6 mois")
    BILL_AMT_TREND = serializers.FloatField(help_text="Solde du dernier mois moins celui d'il y a 6 mois")
    BILL_AMT_MAX = serializers.FloatField(help_text="Solde maximal sur 6 mois")
    PAY_AMT_MEAN = serializers.FloatField(min_value=0, help_text="Paiement mensuel moyen")
    PAY_RATIO = serializers.FloatField(min_value=0, help_text="PAY_AMT_MEAN / BILL_AMT_MEAN (0 si solde <= 0)")

    def validate(self, attrs):
        if attrs["BILL_AMT_MAX"] < attrs["BILL_AMT_MEAN"]:
            raise serializers.ValidationError(
                {"BILL_AMT_MAX": "Le solde maximal ne peut pas être inférieur au solde moyen."}
            )
        return attrs


class PredictionSerializer(serializers.Serializer):
    risk_score = serializers.FloatField()
    prediction = serializers.ChoiceField(choices=["défaut", "sain"])
    threshold = serializers.FloatField()
    risk_level = serializers.ChoiceField(choices=["faible", "moyen", "élevé"])
    requested_by = serializers.CharField()


class HealthSerializer(serializers.Serializer):
    status = serializers.CharField()
    model_loaded = serializers.BooleanField()
    threshold = serializers.FloatField(allow_null=True)


class DemoTokenSerializer(serializers.Serializer):
    access = serializers.CharField()
    refresh = serializers.CharField()
