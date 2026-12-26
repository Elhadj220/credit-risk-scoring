// Exécuté par le lanceur intégré à Node : npm test
import assert from 'node:assert/strict'
import test from 'node:test'
import { DEFAULT_VALUES, GROUPS, toFeatures } from './features.js'

test('chaque champ du formulaire a une valeur initiale, et inversement', () => {
  const keys = GROUPS.flatMap((g) => g.fields.map((f) => f.key))
  assert.deepEqual([...keys].sort(), Object.keys(DEFAULT_VALUES).sort())
})

test('les valeurs négatives sont conservées', () => {
  const f = toFeatures({ ...DEFAULT_VALUES, PAY_0: '-1', BILL_AMT_TREND: '-1500' })
  assert.equal(f.PAY_0, -1)
  assert.equal(f.BILL_AMT_TREND, -1500)
})

test('PAY_RATIO est calculé comme dans le pipeline Python', () => {
  assert.equal(toFeatures(DEFAULT_VALUES).PAY_RATIO, 0.3)
  assert.equal(toFeatures({ ...DEFAULT_VALUES, BILL_AMT_MEAN: '0' }).PAY_RATIO, 0)
  assert.equal(toFeatures({ ...DEFAULT_VALUES, BILL_AMT_MEAN: '-50' }).PAY_RATIO, 0)
})
