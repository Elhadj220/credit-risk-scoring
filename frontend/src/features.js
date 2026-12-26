const REPAYMENT_OPTIONS = [
  [-2, 'Pas de consommation'],
  [-1, 'Payé intégralement'],
  [0, 'Paiement minimum'],
  ...Array.from({ length: 8 }, (_, i) => [i + 1, `${i + 1} mois de retard`]),
]

export const GROUPS = [
  {
    title: 'Client',
    fields: [
      { key: 'LIMIT_BAL', label: 'Limite de crédit', min: 1 },
      { key: 'AGE', label: 'Âge', min: 18, max: 120, step: 1 },
      { key: 'SEX', label: 'Sexe', options: [[1, 'Homme'], [2, 'Femme']] },
      {
        key: 'EDUCATION', label: 'Études',
        options: [[1, 'Master et plus'], [2, 'Université'], [3, 'Lycée'], [4, 'Autre']],
      },
      { key: 'MARRIAGE', label: 'Situation', options: [[1, 'Marié'], [2, 'Célibataire'], [3, 'Autre']] },
    ],
  },
  {
    title: 'Historique de remboursement',
    fields: [
      { key: 'PAY_0', label: 'Dernier mois', options: REPAYMENT_OPTIONS },
      { key: 'PAY_2', label: 'Il y a 2 mois', options: REPAYMENT_OPTIONS },
      { key: 'PAY_3', label: 'Il y a 3 mois', options: REPAYMENT_OPTIONS },
      { key: 'PAY_4', label: 'Il y a 4 mois', options: REPAYMENT_OPTIONS },
      { key: 'PAY_5', label: 'Il y a 5 mois', options: REPAYMENT_OPTIONS },
      { key: 'PAY_6', label: 'Il y a 6 mois', options: REPAYMENT_OPTIONS },
    ],
  },
  {
    title: 'Soldes et paiements sur 6 mois',
    fields: [
      { key: 'BILL_AMT_MEAN', label: 'Solde moyen' },
      { key: 'BILL_AMT_MAX', label: 'Solde maximal' },
      { key: 'BILL_AMT_TREND', label: 'Évolution du solde' },
      { key: 'PAY_AMT_MEAN', label: 'Paiement mensuel moyen', min: 0 },
    ],
  },
]

export const DEFAULT_VALUES = {
  LIMIT_BAL: '50000', SEX: '2', EDUCATION: '2', MARRIAGE: '2', AGE: '35',
  PAY_0: '0', PAY_2: '0', PAY_3: '0', PAY_4: '0', PAY_5: '0', PAY_6: '0',
  BILL_AMT_MEAN: '10000', BILL_AMT_MAX: '20000', BILL_AMT_TREND: '0', PAY_AMT_MEAN: '3000',
}

/** Convertit la saisie (texte) en variables du modèle. PAY_RATIO est déduit, comme à l'entraînement. */
export function toFeatures(values) {
  const features = Object.fromEntries(Object.entries(values).map(([k, v]) => [k, Number(v)]))
  const { BILL_AMT_MEAN: bill, PAY_AMT_MEAN: paid } = features
  return { ...features, PAY_RATIO: bill > 0 ? paid / bill : 0 }
}
