import { useState } from "react";
import type { SessionListItem } from "../../api/types";
import { relativeTime } from "../../lib/conversation";
import { Icon } from "../icons";
import { Button, Skeleton } from "../ui";
import { useNow } from "./workspace";

export const UNTITLED = "Untitled conversation";

function RenameField({ initial, onDone }: { initial: string; onDone: (title: string | null) => void }) {
  const [value, setValue] = useState(initial);
  return (
    <input
      className="input min-h-8 px-2 py-1 text-sm"
      aria-label="Conversation title"
      autoFocus
      maxLength={120}
      value={value}
      onChange={(event) => setValue(event.target.value)}
      onKeyDown={(event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          onDone(value.trim());
        } else if (event.key === "Escape") {
          event.preventDefault();
          onDone(null);
        }
      }}
      onBlur={() => onDone(value.trim())}
    />
  );
}

/** Recent conversations: open one, start one, rename or archive one. */
export function SessionList({
  items,
  activeId,
  showArchived,
  onToggleArchived,
  onOpen,
  onNew,
  onRename,
  onArchive,
}: {
  items: SessionListItem[] | null;
  activeId: number | null;
  showArchived: boolean;
  onToggleArchived: (show: boolean) => void;
  onOpen: (id: number) => void;
  onNew: () => void;
  onRename: (id: number, title: string) => void;
  onArchive: (id: number, archived: boolean) => void;
}) {
  const [renaming, setRenaming] = useState<number | null>(null);
  const now = useNow();
  return (
    <nav aria-label="Conversations" className="flex min-h-0 flex-1 flex-col">
      <div className="shrink-0 p-3">
        <Button variant="primary" icon="plus" className="w-full" onClick={onNew}>
          New conversation
        </Button>
      </div>
      <div className="min-h-0 flex-1 overflow-y-auto px-2 pb-2">
        {items === null ? (
          <div className="space-y-2 p-1" aria-hidden="true">
            <Skeleton className="h-12" />
            <Skeleton className="h-12" />
          </div>
        ) : items.length === 0 ? (
          <p className="px-2 py-3 text-xs text-fg-subtle">
            {showArchived ? "No conversations yet." : "No open conversations."}
          </p>
        ) : (
          <ul className="space-y-0.5">
            {items.map((item) => {
              const active = item.id === activeId;
              const title = item.title || UNTITLED;
              return (
                <li
                  key={item.id}
                  className={`group/row relative flex items-center gap-1 rounded-control ${
                    active ? "bg-panel3" : "hover:bg-panel2"
                  }`}
                >
                  {renaming === item.id ? (
                    <div className="flex-1 p-1.5">
                      <RenameField
                        initial={item.title}
                        onDone={(next) => {
                          setRenaming(null);
                          if (next !== null && next !== item.title) onRename(item.id, next);
                        }}
                      />
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="flex min-w-0 flex-1 items-center gap-2.5 rounded-control p-1.5 text-left"
                      aria-current={active ? "true" : undefined}
                      onClick={() => onOpen(item.id)}
                    >
                      <span className="size-10 shrink-0 overflow-hidden rounded-control bg-panel2">
                        {item.cover ? (
                          <img
                            src={item.cover.thumb_url || item.cover.url}
                            alt=""
                            className="size-full object-cover"
                            loading="lazy"
                          />
                        ) : (
                          <span className="flex size-full items-center justify-center text-fg-faint">
                            <Icon name="image" size={16} />
                          </span>
                        )}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className={`block truncate text-sm ${active ? "text-fg" : "text-fg-muted"}`}>
                          {title}
                        </span>
                        <span className="block truncate text-2xs text-fg-subtle">
                          {item.archived ? "Archived, " : ""}
                          {relativeTime(item.updated_at, now)}
                        </span>
                      </span>
                    </button>
                  )}
                  {renaming !== item.id && (
                    <div className="flex shrink-0 gap-0.5 pr-1 opacity-0 transition-opacity group-focus-within/row:opacity-100 group-hover/row:opacity-100 pointer-coarse:opacity-100">
                      <button
                        type="button"
                        className="rounded-control px-1.5 py-1 text-2xs text-fg-muted hover:bg-panel3 hover:text-fg"
                        aria-label={`Rename ${title}`}
                        onClick={() => setRenaming(item.id)}
                      >
                        Rename
                      </button>
                      <button
                        type="button"
                        className="rounded-control px-1.5 py-1 text-2xs text-fg-muted hover:bg-panel3 hover:text-fg"
                        aria-label={`${item.archived ? "Restore" : "Archive"} ${title}`}
                        onClick={() => onArchive(item.id, !item.archived)}
                      >
                        {item.archived ? "Restore" : "Archive"}
                      </button>
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </div>
      <label className="flex shrink-0 items-center gap-2 border-t border-edge px-4 py-3 text-xs text-fg-muted">
        <input
          type="checkbox"
          checked={showArchived}
          onChange={(event) => onToggleArchived(event.target.checked)}
        />
        Show archived
      </label>
    </nav>
  );
}
