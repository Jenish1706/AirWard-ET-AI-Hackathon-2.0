import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import Officer from './Officer.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <Officer />
  </StrictMode>,
)
