-- StatterGram: a public bucket for the landing-page teaser (top 2 scorers only).
-- Paste into Supabase > SQL Editor > New query, then click Run.
insert into storage.buckets (id, name, public)
values ('teaser', 'teaser', true)
on conflict (id) do update set public = true;
