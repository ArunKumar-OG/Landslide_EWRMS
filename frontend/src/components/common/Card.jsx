export default function Card({ title, icon: Icon, action, className = '', children }) {
  return (
    <section className={`min-w-0 rounded-xl border border-line bg-card p-4 sm:p-5 ${className}`}>
      {title && (
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-semibold">
            {Icon && <Icon size={16} className="text-info" aria-hidden="true" />}
            {title}
          </h2>
          {action}
        </div>
      )}
      {children}
    </section>
  )
}
