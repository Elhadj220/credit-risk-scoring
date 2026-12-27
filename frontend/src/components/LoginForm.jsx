import { useState } from 'react'
import { demoEnabled, errorMessage, login, loginDemo } from '../api/client'

export default function LoginForm({ onSuccess }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError]       = useState('')
  const [loading, setLoading]   = useState(false)

  const connect = async (request, fallback) => {
    setLoading(true)
    setError('')
    try {
      await request()
      onSuccess()
    } catch (err) {
      setError(errorMessage(err, fallback))
    } finally {
      setLoading(false)
    }
  }

  const handleSubmit = (e) => {
    e.preventDefault()
    connect(() => login(username, password), 'Identifiants incorrects')
  }

  return (
    <div className="min-h-screen bg-gray-900 flex items-center justify-center">
      <div className="bg-gray-800 p-8 rounded-2xl shadow-2xl w-full max-w-md">
        <h1 className="text-3xl font-bold text-white mb-2">Credit Risk</h1>
        <p className="text-gray-400 mb-8">Évaluation du risque de défaut</p>

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="username" className="text-gray-300 text-sm mb-1 block">Nom d'utilisateur</label>
            <input
              id="username"
              type="text"
              autoComplete="username"
              required
              value={username}
              onChange={e => setUsername(e.target.value)}
              className="w-full bg-gray-700 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>
          <div>
            <label htmlFor="password" className="text-gray-300 text-sm mb-1 block">Mot de passe</label>
            <input
              id="password"
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={e => setPassword(e.target.value)}
              className="w-full bg-gray-700 text-white rounded-lg px-4 py-3 focus:outline-none focus:ring-2 focus:ring-blue-500"
            />
          </div>

          {error && <p role="alert" className="text-red-400 text-sm">{error}</p>}

          <button
            type="submit"
            disabled={loading}
            className="w-full bg-blue-600 hover:bg-blue-700 text-white font-semibold py-3 rounded-lg transition disabled:opacity-50"
          >
            {loading ? 'Connexion…' : 'Se connecter'}
          </button>
        </form>

        {demoEnabled && (
          <div className="mt-6 pt-6 border-t border-gray-700">
            <button
              type="button"
              disabled={loading}
              onClick={() => connect(loginDemo, "La démonstration n'est pas disponible pour le moment.")}
              className="w-full bg-gray-700 hover:bg-gray-600 text-white font-semibold py-3 rounded-lg transition disabled:opacity-50"
            >
              Essayer la démo
            </button>
            <p className="text-gray-400 text-sm mt-2">Sans compte. Le premier chargement peut prendre une minute.</p>
          </div>
        )}
      </div>
    </div>
  )
}