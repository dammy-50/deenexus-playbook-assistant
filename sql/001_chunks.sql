-- Run once in a NEW Supabase project (not the LMS database), in the SQL editor.
-- 768 must match EMBED_DIM in src/playbook_assistant/config.py.
create extension if not exists vector;

create table if not exists chunks (
  id text primary key,
  source text not null,
  heading_path text[] not null,
  text text not null,
  embedding vector(768) not null
);

create index if not exists chunks_embedding_hnsw
  on chunks using hnsw (embedding vector_cosine_ops);

-- The API only reads with a server-side connection string; keep the table closed to
-- anonymous clients.
alter table chunks enable row level security;
