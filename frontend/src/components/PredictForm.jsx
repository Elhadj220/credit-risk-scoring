import { useState } from 'react'
import { errorMessage, predict } from '../api/client'
import { DEFAULT_VALUES, GROUPS, toFeatures } from '../features'
import ResultCard from './ResultCard'

const INPUT_CLASS = 'w-full bg-gray-700 text-white rounded-lg px-3 py-2 focus:outline-none focus:ring-2 focus:ring-blue-500'

function Field({ field, value, onChange }) {
  const { key, label, options, min, max, step = 'any' } = field
  const props = {
    id: key, value, required: true, className: INPUT_CLASS,
    onChange: (e) => onChange(key, e.target.value),
  }
  return (
    <div>
      <label htmlFor={key} className="text-gray-300 text-sm mb-1 block">{label}</label>
      {options ? (
        <select {...props}>
          {options.map(([code, text]) => <option key={code} value={code}>{text}</option>)}
        </select>
      ) : (
        <input type="number" min={min} max={max} step={step} {...props} />
      )}
    </div>
  )
}

export default function PredictForm() {
  const [values, setValues] = useState(DEFAULT_VALUES)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const handleChange = (key, value) => {
    setValues((prev) => ({ ...prev, [key]: value }))
    setResult(null) // le résultat affiché ne correspondrait plus à la saisie
  }

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError('')
    try {
      setResult(await predict(toFeatures(values)))
    } catch (err) {
      setResult(null)
      setError(errorMessage(err, "L'analyse a échoué. Réessayez."))
    } finally {
      setLoading(false)
    }
  }

  return (
    <div>
      <form onSubmit={handleSubmit} className="space-y-6">
        {GROUPS.map(({ title, fields }) => (
          <fieldset key={title}>
            <legend className="text-white font-semibold mb-3">{title}</legend>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
              {fields.map((field) => (
                <Field key={field.key} field={field} value={values[field.key]} onChange={handleChange} />
              ))}
            </div>
          </fieldset>
        ))}

        {error && <p role="alert" className="text-red-400 text-sm">{error}</p>}

        <button
          type="submit"
          disabled={loading}
          className="w-full bg-blue-600 hover:bg-blue-700 text-white font-semibold py-3 rounded-lg transition disabled:opacity-50"
        >
          {loading ? 'Analyse en cours…' : 'Analyser le risque client'}
        </button>
      </form>

      <div aria-live="polite">
        <ResultCard result={result} />
      </div>
    </div>
  )
}
