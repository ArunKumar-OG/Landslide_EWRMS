import { useEffect, useRef, useState } from 'react'
import Header from './components/layout/Header'
import Sidebar from './components/layout/Sidebar'
import { PAGES } from './components/layout/navigation'
import { DataProvider } from './hooks/useData'

const pageFromHash = () => PAGES.find((p) => `#${p.id}` === window.location.hash) ?? PAGES[0]

export default function App() {
  const [page, setPage] = useState(pageFromHash)
  const drawer = useRef(null)

  useEffect(() => {
    const onChange = () => {
      setPage(pageFromHash())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', onChange)
    return () => window.removeEventListener('hashchange', onChange)
  }, [])

  const close = () => drawer.current.close()
  const Page = page.component

  return (
    <DataProvider>
      <aside className="fixed inset-y-0 left-0 z-30 hidden lg:block">
        <Sidebar pages={PAGES} current={page.id} />
      </aside>
      {/* Native modal dialog: traps focus and closes on Escape. */}
      <dialog ref={drawer} aria-label="Navigation" onClick={(e) => e.target === drawer.current && close()}
        className="m-0 h-dvh max-h-none bg-side p-0 text-ink backdrop:bg-black/60">
        <Sidebar pages={PAGES} current={page.id} onNavigate={close} onClose={close} />
      </dialog>
      <div className="flex min-h-dvh flex-col lg:pl-64">
        <Header page={page} onMenu={() => drawer.current.showModal()} />
        <main className="min-w-0 flex-1 p-4 sm:p-6"><Page /></main>
        <footer className="border-t border-line px-4 py-3 text-xs text-muted sm:px-6">
          Research prototype and demonstration system — not an operational landslide warning system.
        </footer>
      </div>
    </DataProvider>
  )
}
