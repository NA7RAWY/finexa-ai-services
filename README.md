# Finexa AI Services

Production-ready AI backend powering Finexa, an AI-driven personal finance platform.

## Features

- Speech-to-Text Transaction Capture
- OCR Receipt Processing
- AI Transaction Parsing
- Conversational Finance Assistant
- Tool Calling Workflows
- FastAPI Backend
- Gemini-powered AI Services

## Architecture

```mermaid
flowchart TD
    U[User] --> API[FastAPI AI Services]

    API --> STT[Speech-to-Text Service]
    API --> OCR[OCR Receipt Service]
    API --> PARSER[Transaction Parser]
    API --> CHAT[Chat Agent]

    STT --> GEMINI[Gemini / AI Model]
    OCR --> GEMINI
    PARSER --> GEMINI
    CHAT --> TOOLS[Tool Calling]

    TOOLS --> FINEXA[Finexa Backend API]
    PARSER --> FINEXA

    FINEXA --> DB[(Database)]
```