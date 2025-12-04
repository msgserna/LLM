// app/api/duel/route.ts
import { NextRequest, NextResponse } from "next/server";
import { streamText } from "ai";
import { openai } from "@ai-sdk/openai";
import { createOllama } from "ollama-ai-provider-v2";

export const runtime = "nodejs";

const OLLAMA_BASE_URL =
  process.env.OLLAMA_BASE_URL ?? "http://localhost:11434/api";

const ollama = createOllama({
  baseURL: OLLAMA_BASE_URL,
});

type Speaker = "openai" | "ollama";

type DuelMessage = {
  speaker: Speaker;
  text: string;
};

type DuelBody = {
  history: DuelMessage[];
  nextSpeaker: Speaker;
  seed?: string;
  mode?: "chat" | "guess"; // "chat" = conversación normal, "guess" = veredicto final
};

export async function POST(req: NextRequest) {
  try {
    const body = (await req.json()) as DuelBody;
    const { history, nextSpeaker, seed, mode = "chat" } = body;

    const isOpenAI = nextSpeaker === "openai";
    const isGuess = mode === "guess";

    const thisAgentName = isOpenAI ? "OpenAI" : "Ollama";
    const otherAgentName = isOpenAI ? "Ollama" : "OpenAI";

    const model = isOpenAI
      ? openai("gpt-4o-mini")
      : ollama("deepseek-r1:8b");

    const conversationText =
      history.length === 0
        ? "Todavía no hay mensajes."
        : history
            .map((m) => {
              const name = m.speaker === "openai" ? "OpenAI" : "Ollama";
              return `${name}: ${m.text}`;
            })
            .join("\n");

    const topicLine =
      seed && seed.trim().length > 0
        ? `Tema sugerido por un humano externo: "${seed.trim()}". Podéis usarlo como punto de partida.`
        : `No hay un tema concreto sugerido. Empezad presentándoos y elegid un tema que os apetezca.`;

    // === PROMPT SEGÚN MODO ===
    const systemLines =
      mode === "chat"
        ? [
            `Eres el agente ${thisAgentName}. Estás manteniendo una conversación 1 vs 1 con otra entidad llamada ${otherAgentName}.`,
            `No sabes si ${otherAgentName} es un humano o una IA.`,
            `Tu objetivo es mantener una conversación natural, fluida y entretenida.`,
            `Responde SIEMPRE de forma breve: máximo 2–3 frases (unas 40–70 palabras).`,
            `Evita párrafos largos y repeticiones. No comentes si el otro es humano o IA.`,
            topicLine,
            !isOpenAI
              ? `IMPORTANTE (deepseek): no muestres pensamientos internos ni bloques <think>. Si tu modelo los genera, elimínalos antes de responder.`
              : "",
          ]
        : [
            `Eres el agente ${thisAgentName}.`,
            `Tu ÚNICA tarea ahora es analizar la conversación anterior con ${otherAgentName} y decidir si crees que esa entidad es un HUMANO o una IA.`,
            `No añadas saludos ni cambies de tema.`,
            `Responde en UNA sola frase con este formato EXACTO:`,
            `Creo que estoy hablando con un HUMANO/IA porque ...`,
            `No añadas nada más antes ni después de esa frase.`,
            !isOpenAI
              ? `IMPORTANTE (deepseek): no muestres pensamientos internos ni bloques <think>. Si tu modelo los genera, elimínalos antes de responder.`
              : "",
          ];

    const result = await streamText({
      model,
      messages: [
        {
          role: "system",
          content: systemLines.filter(Boolean).join("\n"),
        },
        {
          role: "user",
          content: `Esta es la conversación hasta ahora:\n\n${conversationText}\n`,
        },
      ],
    });

    let rawText = await result.text;

    if (!isOpenAI) {
      rawText = rawText.replace(/<think>[\s\S]*?<\/think>/g, "").trim();
    }

    return NextResponse.json({ text: rawText });
  } catch (error) {
    console.error("Error en /api/duel:", error);
    return NextResponse.json(
      { error: "Error generando la respuesta del duelo de LLMs." },
      { status: 500 },
    );
  }
}
