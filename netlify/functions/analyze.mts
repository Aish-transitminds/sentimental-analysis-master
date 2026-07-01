import type { Config, Context } from "@netlify/functions";

type Scores = {
  positive: number;
  neutral: number;
  negative: number;
};

const positiveWords = new Set([
  "amazing", "awesome", "best", "brilliant", "calm", "celebrate", "clear", "confident",
  "delight", "delighted", "easy", "excellent", "fantastic", "fast", "friendly", "glad",
  "good", "great", "happy", "helpful", "impressive", "improved", "joy", "kind", "like",
  "love", "loved", "nice", "perfect", "pleased", "positive", "recommend", "reliable",
  "smooth", "strong", "success", "successful", "superb", "supportive", "thanks", "thrilled",
  "trust", "valuable", "win", "wonderful"
]);

const negativeWords = new Set([
  "angry", "awful", "bad", "broken", "confusing", "crash", "crashed", "cruel", "damage",
  "delayed", "difficult", "disappoint", "disappointed", "disaster", "fail", "failed",
  "failure", "fear", "frustrating", "hate", "hated", "horrible", "issue", "late", "loss",
  "lost", "negative", "pain", "poor", "problem", "sad", "slow", "terrible", "toxic",
  "trouble", "unhappy", "unreliable", "upset", "worse", "worst", "wrong"
]);

const intensifiers = new Set(["very", "extremely", "incredibly", "really", "so", "too"]);
const negators = new Set(["not", "never", "no", "none", "hardly", "barely", "without"]);

export default async (request: Request, context: Context) => {
  if (request.method !== "POST") {
    return json({ error: "Use POST to analyze sentiment." }, 405);
  }

  try {
    const payload = await request.json().catch(() => ({}));
    const pathname = new URL(request.url).pathname;
    const route = pathname.endsWith("/url") ? "url" : pathname.endsWith("/text") ? "text" : context.params?.type;

    let text = "";
    if (route === "url") {
      if (!payload.url || typeof payload.url !== "string") {
        return json({ error: "A URL is required." }, 400);
      }
      text = await extractTextFromUrl(payload.url);
    } else {
      if (!payload.text || typeof payload.text !== "string") {
        return json({ error: "Text is required." }, 400);
      }
      text = payload.text;
    }

    if (!text.trim()) {
      return json({ error: "No text could be found to analyze." }, 400);
    }

    const scores = analyzeSentiment(text);
    const sentiment = dominantSentiment(scores);

    return json({ sentiment, scores });
  } catch (error) {
    const message = error instanceof Error ? error.message : "Analysis failed.";
    return json({ error: message }, 500);
  }
};

export const config: Config = {
  path: ["/analyze/text", "/analyze/url"]
};

function analyzeSentiment(text: string): Scores {
  const words = text.toLowerCase().match(/[a-z']+/g) ?? [];
  let positive = 0;
  let negative = 0;

  for (let index = 0; index < words.length; index += 1) {
    const word = words[index];
    let weight = intensifiers.has(words[index - 1]) ? 1.6 : 1;
    const isNegated = negators.has(words[index - 1]) || negators.has(words[index - 2]);

    if (positiveWords.has(word)) {
      if (isNegated) {
        negative += weight;
      } else {
        positive += weight;
      }
    }

    if (negativeWords.has(word)) {
      if (isNegated) {
        positive += weight;
      } else {
        negative += weight;
      }
    }
  }

  const emotional = positive + negative;
  const neutralBase = Math.max(2, Math.min(words.length / 12, 8));
  const total = emotional + neutralBase;

  return {
    positive: round(positive / total),
    neutral: round(neutralBase / total),
    negative: round(negative / total)
  };
}

async function extractTextFromUrl(rawUrl: string): Promise<string> {
  const url = new URL(rawUrl);
  if (!["http:", "https:"].includes(url.protocol)) {
    throw new Error("Only HTTP and HTTPS URLs can be analyzed.");
  }

  const response = await fetch(url, {
    headers: {
      "user-agent": "SentimentPulse/1.0"
    },
    signal: AbortSignal.timeout(10000)
  });

  if (!response.ok) {
    throw new Error("The URL could not be fetched.");
  }

  const html = await response.text();
  return html
    .replace(/<script[\s\S]*?<\/script>/gi, " ")
    .replace(/<style[\s\S]*?<\/style>/gi, " ")
    .replace(/<[^>]+>/g, " ")
    .replace(/&nbsp;/g, " ")
    .replace(/&amp;/g, "&")
    .replace(/&#39;/g, "'")
    .replace(/&quot;/g, '"')
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 12000);
}

function dominantSentiment(scores: Scores): string {
  if (scores.positive > scores.negative && scores.positive > scores.neutral) {
    return "Positive";
  }
  if (scores.negative > scores.positive && scores.negative > scores.neutral) {
    return "Negative";
  }
  return "Neutral";
}

function round(value: number): number {
  return Math.round(value * 1000) / 1000;
}

function json(body: unknown, status = 200): Response {
  return Response.json(body, {
    status,
    headers: {
      "cache-control": "no-store"
    }
  });
}

