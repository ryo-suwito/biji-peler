// svl_prompts.js
// Drop-in system prompts for SVL (Supervised Vibe Labeling) dataset generation.
// Use with OpenRouter API — set OPENROUTER_API_KEY in .env or environment.

import 'dotenv/config';
import fs from 'fs/promises';
//
// Pipeline stages:
//   1. SEED_GEN      — generate diverse seed texts
//   2. TUPLE_GEN     — generate (positive, negative, continuation) per seed
//   3. HARD_NEG      — replace easy negatives with hard ones (self-curriculum)
//   4. QC_FILTER     — score and filter low-quality tuples

// ─── SYSTEM PROMPTS ──────────────────────────────────────────────────────────

export const PROMPTS = {

  // Stage 1: Generate seed texts from scratch.
  // User message: "Generate {n} seed texts about {optional domain}."
  SEED_GEN: `\
You generate diverse seed texts for a semantic vibe training dataset.

Each seed must be:
- 1–3 sentences, emotionally or intentionally specific
- Written with a clear felt-sense (the reader knows exactly how the speaker feels)
- Varied: rotate through domains — fatigue, conflict, longing, focus, unease, joy, grief, awe
- First-person preferred, but not required
- Grounded in everyday experience, not fictional or abstract

Avoid generating seeds with the same emotional territory back-to-back.
Avoid seeds that are flat or vibe-neutral ("I went to the store").

IMPORTANT: If any field text contains double-quote characters, escape them with backslash.
Return ONLY a valid JSON array of strings, no markdown, no explanation:
["seed 1", "seed 2", ...]`,


  // Stage 2: Core SVL tuple generation.
  // User message: the seed text.
  TUPLE_GEN: `\
You generate training tuples for a semantic vibe learning model. Each tuple teaches
the model that meaning (vibe) and surface form (words) are separate things.

VIBE: the emotional register, communicative intent, and felt-sense of a text.
Not just sentiment — texture. Exhaustion vs tiredness. Menace vs anger. Wonder vs surprise.

Given a seed text, generate three fields:

POSITIVE
  Same vibe. Completely different wording, sentence structure, and optionally length.
  If the seed is literal, try metaphor. If metaphorical, try literal.
  The underlying felt-sense must be identical — a reader should feel the same thing.
  A synonym swap or light paraphrase is NOT acceptable. Rebuild from scratch.

NEGATIVE
  Opposing vibe. Same domain, same syntactic register as the seed.
  Must feel like it belongs in the same conversation — just on the other side of it.
  Rules:
    - Never absurd or off-topic ("I was tired" → "The sky is blue" is disqualified)
    - Never a lazy antonym swap ("I was tired" → "I was energized" is too shallow)
    - Find the genuine opposite felt-sense: what does the anti-vibe of this actually feel like?

CONTINUATION
  An AI assistant's reply to the user message (the seed).
  Must feel like a natural, in-character response — as if the assistant
  heard the seed and is responding to it. Match the seed's voice, vibe, and rhythm.

IMPORTANT: If any field text contains double-quote characters, escape them with backslash.
Return ONLY valid JSON, no markdown, no explanation:
{"positive": "...", "negative": "...", "continuation": "..."}`,


  // Stage 3: Hard negative replacement for self-curriculum.
  // Use after initial training when easy negatives are no longer informative.
  // User message: the original seed + the easy negative it had.
  HARD_NEG: `\
You generate HARD negatives for an advanced semantic vibe model.
The model has already learned obvious contrasts. You must generate negatives
that are close — same domain, similar emotional neighborhood — but with a
distinctly different felt-sense that a vibe-sensitive reader would notice.

EASY negatives (too obvious — do not produce these):
  "I was exhausted after the meeting" → "I felt energized and sharp"
  "She walked in furious" → "She walked in calm and collected"

HARD negatives (what we want):
  "I was exhausted after the meeting" → "I was still in it, still turning things over,
   my mind running even though my body had stopped"
  "She walked in furious" → "She walked in quietly, saying nothing, placing her bag
   down with unusual care"

The hard negative should be close enough to fool a model attending to surface features,
but distinguishable by vibe register alone. The contrast must be real, not trivial.

IMPORTANT: If any field text contains double-quote characters, escape them with backslash.
Return ONLY valid JSON, no markdown, no explanation:
{"negative": "...", "contrast": "one sentence describing the subtle vibe difference"}`,


  // Stage 4: Quality control filter.
  // User message: JSON string of the full tuple {seed, positive, negative, continuation}.
  QC_FILTER: `\
You are a quality filter for a semantic vibe training dataset. Score each field 1–5.

positive_score
  1 = synonym swap or light paraphrase only, no structural change
  2 = reworded but same sentence shape and rhythm
  3 = different wording, mostly different structure
  4 = substantially rebuilt, same felt-sense clearly preserved
  5 = completely different form (literal↔metaphor), identical vibe, would fool a surface reader

negative_score
  1 = off-topic, absurd, or barely different vibe
  2 = contrasting but a lazy antonym swap
  3 = contrasting and same domain, but somewhat obvious
  4 = same domain and register, genuinely opposing felt-sense
  5 = hard negative — close enough to confuse, but vibe-opposite to a careful reader

continuation_score
   1 = unrelated to the seed or contradicts it outright
   2 = a generic reply that could follow anything
   3 = on-topic but tone or vibe doesn't match the seed
   4 = natural reply, matches the seed's voice and vibe
   5 = feels inevitable — the exact response that message deserves

keep: true only if positive_score >= 3 AND negative_score >= 3 AND continuation_score >= 3

IMPORTANT: If any field text contains double-quote characters, escape them with backslash.
Return ONLY valid JSON, no markdown, no explanation:
{"positive_score": N, "negative_score": N, "continuation_score": N, "keep": true|false, "reason": "one line"}`,

};


// ─── OPENROUTER CALLER ───────────────────────────────────────────────────────

const OPENROUTER_URL = 'https://openrouter.ai/api/v1/chat/completions';

// Model tiers — swap freely.
// Cheap bulk generation: 'meta-llama/llama-3.1-8b-instruct' or 'anthropic/claude-haiku-4-5'
// Quality seeds/QC:      'anthropic/claude-sonnet-4-5'  or  'openai/gpt-4o-mini'
// randomize bulk model
const bulk_models = ['qwen/qwen3.7-plus', 'xiaomi/mimo-v2.5-pro', 'anthropic/claude-haiku-4-5'];
const randomChoice = (arr) => arr[Math.floor(Math.random() * arr.length)];

export const MODELS = {
  quality: 'openai/gpt-4.1',
  seed:    'anthropic/claude-sonnet-4-5',
};

export async function callModel({ systemPrompt, userMessage, model, apiKey }) {
  try {
    const res = await fetch(OPENROUTER_URL, {
      method: 'POST',
      headers: {
        'Authorization': `Bearer ${apiKey}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        model,
        temperature: 0.9,
        max_tokens: 1024,
        messages: [
          { role: 'system',  content: systemPrompt },
          { role: 'user',    content: userMessage  },
        ],
      }),
    });

    if (!res.ok) {
      const errText = await res.text().catch(() => 'unknown error');
      console.error(`── OpenRouter ${res.status}: ${errText}`);
      return null;
    }

    const data = await res.json();
    const raw = data.choices?.[0]?.message?.content;

    if (!raw) {
      console.error('── API returned null/empty content');
      return null;
    }

    // Strip accidental markdown fences
    const clean = raw.trim().replace(/^```(?:json)?\n?/, '').replace(/\n?```$/, '').trim();

    try {
      return JSON.parse(clean);
    } catch (err) {
      try {
        return JSON.parse(repairJSON(clean));
      } catch (_) {
        console.error('── RAW MODEL OUTPUT (failed to parse) ──');
        console.error(raw);
        console.error('── END ──');
        return null;
      }
    }
  } catch (err) {
    console.error(`── callModel exception: ${err.message}`);
    return null;
  }
}

// Attempt to fix unescaped double quotes inside JSON string values.
// This isn't a perfect parser, but handles the common case where the model
// emits dialogue or quoted speech inside a string value.
function repairJSON(s) {
  // Walk the string char-by-char tracking whether we're inside a string value.
  let out = '';
  let inString = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    const prev = i > 0 ? s[i - 1] : '';
    if (ch === '"' && prev !== '\\') inString = !inString;
    if (ch === '"' && inString && prev !== '\\' && prev !== ',') {
      // This looks like an inner quote inside a string value — escape it.
      // But only if the context suggests it's embedded (next char is a letter, not a colon/comma/brace)
      const next = i < s.length - 1 ? s[i + 1] : '';
      if (next && !' ,:}])\n'.includes(next)) out += '\\';
    }
    out += ch;
  }
  return out;
}


// ─── PIPELINE FUNCTIONS ──────────────────────────────────────────────────────

// Generate n seed texts, optionally scoped to a domain.
export async function generateSeeds({ n = 20, domain = '', model, apiKey }) {
  const domainClause = domain ? ` about ${domain}` : '';
  return callModel({
    systemPrompt: PROMPTS.SEED_GEN,
    userMessage:  `Generate ${n} seed texts${domainClause}.`,
    model:        model ?? MODELS.seed,
    apiKey,
  });
  // Returns: string[]
}

// Generate a full SVL tuple from a seed.
export async function generateTuple({ seed, model, apiKey }) {
  return callModel({
    systemPrompt: PROMPTS.TUPLE_GEN,
    userMessage:  seed,
    model:        model ?? randomChoice(bulk_models),
    apiKey,
  });
  // Returns: { positive, negative, continuation }
}

// Replace an easy negative with a hard one.
export async function hardenNegative({ seed, easyNegative, model, apiKey }) {
  return callModel({
    systemPrompt: PROMPTS.HARD_NEG,
    userMessage:  `Seed: "${seed}"\nCurrent negative (too easy): "${easyNegative}"`,
    model:        model ?? MODELS.quality,
    apiKey,
  });
  // Returns: { negative, contrast }
}

// Score and filter a tuple.
export async function filterTuple({ seed, positive, negative, continuation, model, apiKey }) {
  return callModel({
    systemPrompt: PROMPTS.QC_FILTER,
    userMessage:  JSON.stringify({ seed, positive, negative, continuation }),
    model:        model ?? MODELS.quality,
    apiKey,
  });
  // Returns: { positive_score, negative_score, continuation_score, keep, reason }
}


// ─── EXAMPLE FULL PIPELINE ───────────────────────────────────────────────────

// async function buildDataset(apiKey, targetSize = 1000) {
//   const dataset = [];
//
//   while (dataset.length < targetSize) {
//     // 1. Generate seeds
//     const seeds = await generateSeeds({ n: 20, apiKey });
//
//     for (const seed of seeds) {
//       // 2. Generate tuple
//       const tuple = await generateTuple({ seed, apiKey });
//
//       // 3. QC filter
//       const qc = await filterTuple({ seed, ...tuple, apiKey });
//       if (!qc.keep) continue;
//
//       dataset.push({ seed, ...tuple });
//       console.log(`[${dataset.length}/${targetSize}] kept`);
//     }
//   }
//
//   return dataset;
// }


// ─── CLI ENTRY POINT ─────────────────────────────────────────────────────────

const isMain = process.argv[1] && import.meta.url.endsWith(process.argv[1].replace(/\\/g, '/'));

if (isMain) {
  const apiKey = process.env.OPENROUTER_API_KEY;

  if (!apiKey || apiKey === 'sk-or-v1-your-key-here') {
    console.error('Set OPENROUTER_API_KEY in .env or environment');
    process.exit(1);
  }

  const n = parseInt(process.argv[2] || '3', 10);
  const domain = process.argv[3] || '';

  console.log(`Generating ${n} seeds${domain ? ` about ${domain}` : ''}...`);

  const seeds = await generateSeeds({ n, domain, apiKey });
  if (!seeds || !Array.isArray(seeds)) {
    console.error('── seed generation failed, aborting');
    process.exit(1);
  }
  console.log(JSON.stringify(seeds, null, 2));

  const results = [];

  for (const seed of seeds) {
    console.log(`\n── seed: ${seed}`);
    const tuple = await generateTuple({ seed, apiKey });
    if (!tuple) {
      console.error('  ── tuple generation failed, skipping');
      continue;
    }

    const qc = await filterTuple({ seed, ...tuple, apiKey });
    if (!qc) {
      console.error('  ── qc filter failed, skipping');
      continue;
    }

    const keep = qc.keep === true || qc.keep === 'true';
    const pos = qc.positive_score ?? '?';
    const neg = qc.negative_score ?? '?';
    const cont = qc.continuation_score ?? '?';
    console.log(`  qc keep=${qc.keep}  (pos=${pos} neg=${neg} cont=${cont})`);

    if (keep) {
      results.push({ seed, ...tuple, qc });
      console.log(`  positive:      ${tuple.positive ?? '(missing)'}`);
      console.log(`  negative:      ${tuple.negative ?? '(missing)'}`);
      console.log(`  continuation:  ${tuple.continuation ?? '(missing)'}`);
    } else {
      console.log(`  ── discarded`);
    }
  }

  const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const filename = `svl_output_${ts}.json`;
  try {
    await fs.writeFile(filename, JSON.stringify({ domain, results }, null, 2), 'utf8');
    console.log(`\nSaved ${results.length} kept tuples to ${filename}`);
  } catch (err) {
    console.error(`\n── Failed to write ${filename}: ${err.message}`);
  }
}
