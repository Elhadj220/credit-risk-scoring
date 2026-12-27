import axios from 'axios'

const API_BASE = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000/api'

const client = axios.create({
  baseURL: API_BASE,
  headers: { 'Content-Type': 'application/json' },
})

let onSessionExpired = () => {}
export const setSessionExpiredHandler = (handler) => { onSessionExpired = handler }

export const isAuthenticated = () => Boolean(localStorage.getItem('access_token'))

export const logout = () => {
  localStorage.removeItem('access_token')
  localStorage.removeItem('refresh_token')
}

client.interceptors.request.use((config) => {
  const token = localStorage.getItem('access_token')
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

// Jeton d'accès expiré : on le renouvelle une fois, puis on rejoue la requête.
client.interceptors.response.use(undefined, async (error) => {
  const { config, response } = error
  const refresh = localStorage.getItem('refresh_token')
  if (response?.status !== 401 || config.retried || !refresh) throw error
  try {
    const { data } = await axios.post(`${API_BASE}/token/refresh/`, { refresh })
    localStorage.setItem('access_token', data.access)
  } catch (refreshError) {
    // Une panne réseau ne doit pas déconnecter l'utilisateur.
    if (refreshError.response) {
      logout()
      onSessionExpired()
    }
    throw error
  }
  return client({ ...config, retried: true })
})

const openSession = async (path, credentials) => {
  logout() // un ancien jeton invalide ferait échouer la connexion
  const { data } = await client.post(path, credentials)
  localStorage.setItem('access_token', data.access)
  localStorage.setItem('refresh_token', data.refresh)
}

export const login = (username, password) => openSession('/token/', { username, password })

export const demoEnabled = import.meta.env.VITE_DEMO_ENABLED === 'true'
export const loginDemo = () => openSession('/token/demo/')

export const predict = async (features) => (await client.post('/predict/', features)).data

/** Message lisible à partir d'une erreur axios. */
export function errorMessage(error, fallback) {
  const { response } = error
  if (!response) return 'Serveur injoignable. Il est peut-être en cours de démarrage : réessayez dans une minute.'
  if (response.status === 429) return 'Trop de requêtes. Patientez avant de réessayer.'
  if (response.status === 400 && typeof response.data === 'object') {
    return Object.values(response.data).flat().join(' ')
  }
  return fallback
}
