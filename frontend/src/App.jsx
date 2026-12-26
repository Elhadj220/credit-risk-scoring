import { useEffect, useState } from 'react'
import { isAuthenticated, logout, setSessionExpiredHandler } from './api/client'
import LoginForm from './components/LoginForm'
import DashboardPage from './pages/DashboardPage'

export default function App() {
  const [isAuth, setIsAuth] = useState(isAuthenticated)

  useEffect(() => setSessionExpiredHandler(() => setIsAuth(false)), [])

  const handleLogout = () => {
    logout()
    setIsAuth(false)
  }

  return isAuth
    ? <DashboardPage onLogout={handleLogout} />
    : <LoginForm onSuccess={() => setIsAuth(true)} />
}
