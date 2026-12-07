-- Společný slovník znaků (Supabase, projekt „aplikace-neslysici“).
-- Lidé dobrovolně posílají ukázky znaků – jen body rukou, žádné video.
-- Tento soubor je jen záznam toho, jak je databáze nastavená (už je spuštěný).

create or replace function public.sign_key(p text)
returns text language sql immutable parallel safe set search_path = ''
as $$
  select btrim(regexp_replace(regexp_replace(lower(p), '[[:punct:]„“‚‘”’…–—]+', ' ', 'g'), '\s+', ' ', 'g'));
$$;

create table public.contributions (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  lang text not null check (lang ~ '^[a-z]{3}$'),
  label text not null check (char_length(btrim(label)) between 1 and 60),
  label_key text generated always as (public.sign_key(label)) stored,
  contributor uuid not null,
  frames jsonb not null check (
    jsonb_typeof(frames) = 'array'
    and jsonb_array_length(frames) between 3 and 60
    and octet_length(frames::text) < 90000
  ),
  hidden boolean not null default false   -- true = špatná ukázka, ve slovníku se neobjeví
);

create index contributions_lang_key on public.contributions (lang, label_key) where not hidden;
create index contributions_contributor on public.contributions (contributor, created_at);
create index contributions_created on public.contributions (created_at);

-- Ochrana proti zahlcení.
create or replace function public.contributions_guard()
returns trigger language plpgsql security definer set search_path = ''
as $$
begin
  if (select count(*) from public.contributions
      where contributor = new.contributor and created_at > now() - interval '10 minutes') >= 80 then
    raise exception 'ZP: Příliš mnoho ukázek najednou. Zkuste to prosím za chvíli.';
  end if;
  if (select count(*) from public.contributions
      where contributor = new.contributor and lang = new.lang and label_key = public.sign_key(new.label)) >= 12 then
    raise exception 'ZP: Tenhle znak už máte poslaný dost krát. Děkujeme!';
  end if;
  if (select count(*) from public.contributions where created_at > now() - interval '1 minute') >= 300 then
    raise exception 'ZP: Společný slovník je teď přetížený. Zkuste to prosím později.';
  end if;
  if pg_total_relation_size('public.contributions') > 400 * 1024 * 1024 then
    raise exception 'ZP: Společný slovník je plný. Zkuste to prosím později.';
  end if;
  return new;
end;
$$;
create trigger contributions_guard before insert on public.contributions
  for each row execute function public.contributions_guard();

-- Kdokoli smí ukázku jen přidat. Číst, měnit a mazat přímo nesmí nikdo.
alter table public.contributions enable row level security;
revoke all on public.contributions from anon, authenticated;
grant insert (lang, label, contributor, frames) on public.contributions to anon, authenticated;
create policy contributions_insert on public.contributions
  for insert to anon, authenticated
  with check (hidden = false);

-- Stažení společného slovníku: jen znaky, které poslali aspoň 3 různí lidé.
-- Kdo co poslal, se nevrací.
create or replace function public.shared_vocab(p_lang text, p_wanted text[] default '{}')
returns jsonb language sql stable security definer set search_path = ''
as $$
  with c as (
    select label_key, label, contributor, frames, created_at,
           row_number() over (partition by label_key, contributor order by created_at desc) as rc
    from public.contributions
    where lang = p_lang and not hidden
  ),
  k as (
    select label_key, count(distinct contributor)::int as signers,
           mode() within group (order by label) as label
    from c group by label_key
  ),
  ex as (
    select c.label_key, c.frames,
           row_number() over (partition by c.label_key order by c.rc, c.created_at desc) as rn
    from c join k using (label_key)
    where k.signers >= 3 and c.rc <= 4
  )
  select jsonb_build_object(
    'min', 3,
    'signs', coalesce((
      select jsonb_agg(jsonb_build_object(
               'key', k.label_key, 'label', k.label, 'signers', k.signers,
               'examples', (select jsonb_agg(ex.frames order by ex.rn) from ex
                            where ex.label_key = k.label_key and ex.rn <= 8))
             order by k.signers desc, k.label_key)
      from k where k.signers >= 3), '[]'::jsonb),
    'overview', coalesce((
      select jsonb_agg(jsonb_build_object(
               'key', o.label_key,
               'label', case when o.signers >= 2 then o.label end,
               'signers', o.signers)
             order by o.signers desc, o.label_key)
      from (select * from k
            where k.signers >= 2 or k.label_key = any (coalesce(p_wanted, '{}'))
            order by k.signers desc limit 300) o), '[]'::jsonb)
  );
$$;

-- Smazání vlastních příspěvků. Kód přispěvatele zná jen jeho prohlížeč.
create or replace function public.delete_my_contributions(p_contributor uuid)
returns integer language sql volatile security definer set search_path = ''
as $$
  with d as (delete from public.contributions where contributor = p_contributor returning 1)
  select count(*)::int from d;
$$;

revoke all on function public.shared_vocab(text, text[]) from public, anon, authenticated;
revoke all on function public.delete_my_contributions(uuid) from public, anon, authenticated;
revoke all on function public.contributions_guard() from public, anon, authenticated;
grant execute on function public.shared_vocab(text, text[]) to anon, authenticated;
grant execute on function public.delete_my_contributions(uuid) to anon, authenticated;

-- ===== 2. část (7. 12. 2026): testovací skupiny a připomínky =====
-- Testovací skupina (odkaz …/?skupina=kod): znak poslaný kýmkoli ze skupiny se ostatním ve skupině objeví hned.
alter table public.contributions add column grp text check (grp ~ '^[a-z0-9]{6,24}$');
grant insert (grp) on public.contributions to anon, authenticated;
create index contributions_grp on public.contributions (grp, lang, label_key) where grp is not null and not hidden;

-- shared_vocab(p_lang, p_wanted, p_group): bez skupiny jen veřejné znaky od aspoň 3 lidí,
-- se skupinou navíc všechny znaky skupiny (stačí 1 člověk). Až 8 ukázek na znak, střídavě od různých lidí.
-- (Plné znění funkce je v migraci test_groups_and_feedback v Supabase.)

-- Připomínky testerů ('note'), opravy špatně poznaných slov ('fix': {from, to}) a denní čísla ('stats').
create table public.feedback (
  id bigint generated always as identity primary key,
  created_at timestamptz not null default now(),
  grp text check (grp ~ '^[a-z0-9]{6,24}$'),
  contributor uuid not null,
  kind text not null check (kind in ('note', 'fix', 'stats')),
  body text check (char_length(body) <= 2000),
  data jsonb check (data is null or octet_length(data::text) < 4000)
);
-- Jen přidávat (anon), číst smí jen správce. Ochrana proti zahlcení: 60 zpráv / 10 min na zařízení.
