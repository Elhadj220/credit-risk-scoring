import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import test from 'node:test'

// Sans VITE_API_URL, le site publié appellerait l'API sur l'ordinateur du visiteur.
test("la configuration de production indique l'adresse de l'API", () => {
  const env = readFileSync(new URL('../.env.production', import.meta.url), 'utf8')
  assert.match(env, /^VITE_API_URL=https:\/\/\S+\/api\r?$/m)
})
