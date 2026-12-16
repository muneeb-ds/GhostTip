import { createRoot } from 'react-dom/client';
import App from './App';
import './styles.css';

const rootEl = document.getElementById('root');
if (!rootEl) {
  throw new Error('Missing #root element in index.html');
}

// NOTE: no StrictMode — its dev-only double-effect invocation would grab/release
// the webcam twice on mount, which some drivers handle poorly.
createRoot(rootEl).render(<App />);
