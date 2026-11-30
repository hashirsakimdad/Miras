-- Miras-AI Supabase schema. Run once in the Supabase SQL editor, then create a PRIVATE storage bucket
-- named "miras-documents". The backend uses the service-role key, so RLS stays enabled with no public policies.

create table if not exists public.documents (
    id          text primary key,
    data        jsonb       not null,
    created_at  timestamptz not null default now(),
    updated_at  timestamptz not null default now()
);

create table if not exists public.audit_log (
    document_id text        not null references public.documents (id) on delete restrict,
    seq         integer     not null,
    entry       jsonb       not null,
    hash        char(64)    not null,
    primary key (document_id, seq)
);

alter table public.documents enable row level security;
alter table public.audit_log enable row level security;

-- The audit log is append-only: block updates and deletes even for privileged roles.
create or replace function public.audit_log_append_only() returns trigger language plpgsql as $$
begin
    raise exception 'audit_log is append-only';
end $$;

drop trigger if exists audit_log_no_update on public.audit_log;
create trigger audit_log_no_update before update or delete on public.audit_log
    for each row execute function public.audit_log_append_only();
