-- Run this in your Supabase SQL Editor (in order)

-- 1. Enable pgvector extension
create extension if not exists vector;

-- 2. Main messages table (Slack + Jira unified)
create table if not exists messages (
  id        uuid        default gen_random_uuid() primary key,
  source    text        not null,           -- 'slack' | 'jira'
  channel   text        not null,           -- Slack channel name or Jira ticket key
  author    text        not null,
  content   text        not null,
  timestamp timestamptz not null,
  metadata  jsonb       default '{}',
  embedding vector(384)
);

-- 3. Prevent duplicate inserts from repeated syncs
do $$
begin
  if not exists (
    select 1
    from pg_constraint
    where conname = 'messages_unique'
  ) then
    alter table messages
      add constraint messages_unique unique (source, channel, timestamp, author);
  end if;
end
$$;

-- 4. IVFFlat index for cosine similarity search
create index if not exists messages_embedding_idx
  on messages using ivfflat (embedding vector_cosine_ops)
  with (lists = 100);

-- 5. Index on timestamp for fast recency queries
create index if not exists messages_timestamp_idx
  on messages (timestamp desc);

-- 6. Semantic search function (called from Python via supabase.rpc)
create or replace function match_messages(
  query_embedding vector(384),
  match_count     int default 12
)
returns table (
  id         uuid,
  source     text,
  channel    text,
  author     text,
  content    text,
  timestamp  timestamptz,
  metadata   jsonb,
  similarity float
)
language sql stable
as $$
  select
    id,
    source,
    channel,
    author,
    content,
    timestamp,
    metadata,
    1 - (embedding <=> query_embedding) as similarity
  from messages
  where 1 - (embedding <=> query_embedding) >= 0.35
  order by similarity desc
  limit match_count;
$$;
