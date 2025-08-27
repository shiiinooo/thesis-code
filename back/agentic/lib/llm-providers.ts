import { createOllama } from 'ollama-ai-provider-v2';
import { createOpenAI } from '@ai-sdk/openai';

const ollama = createOllama({});

// OpenAI provider (AI SDK)
const openai = createOpenAI({ apiKey: process.env.OPENAI_API_KEY });

export const modelMistralLarge = ollama('mistral:latest');
export const modelOpenAIGPT5Mini = openai('gpt-4.1');
