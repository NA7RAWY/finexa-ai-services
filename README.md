# Finexa AI Services

Production-ready AI backend powering **Finexa**, an AI-driven personal finance platform that leverages Artificial Intelligence to automate transaction processing, financial tracking, and intelligent user interactions.

---

## Overview

Finexa AI Services provides a collection of AI-powered modules designed to help users manage their finances through natural interactions.

The system combines:

* Speech-to-Text (STT)
* OCR Receipt Processing
* AI Transaction Parsing
* Conversational AI Assistant
* Tool Calling Workflows
* FastAPI Backend Services

to transform unstructured user input into structured financial actions.

---

# Features

## Speech-to-Text Transaction Capture

Convert voice messages into structured financial transactions.

### Example

User says:

> "I spent 250 pounds on groceries today."

System extracts:

```json
{
  "type": "expense",
  "amount": 250,
  "category": "Groceries"
}
```

---

## OCR Receipt Processing

Extract transaction information directly from receipt images.

### Capabilities

* Receipt text extraction
* Merchant detection
* Amount extraction
* Date detection
* Transaction classification

---

## AI Transaction Parser

Transform natural language into structured financial data.

### Example

Input:

```text
Paid 120 EGP for Uber yesterday.
```

Output:

```json
{
  "amount": 120,
  "category": "Transportation",
  "type": "expense"
}
```

---

## Conversational Finance Assistant

AI-powered chat assistant capable of understanding financial requests.

### Examples

* Show my expenses this month
* How much did I spend on food?
* What is my remaining budget?
* Summarize my spending habits

---

## Tool Calling Workflows

The AI Assistant can invoke backend tools to perform actions such as:

* Create Transaction
* Get Transactions
* Analyze Spending
* Retrieve Financial Insights
* Generate Reports

---

# Tech Stack

## Backend

* Python
* FastAPI
* REST APIs

## AI

* Google Gemini
* Prompt Engineering
* Tool Calling

## Processing

* OCR
* Speech-to-Text
* Natural Language Parsing

## Architecture

* Clean Architecture
* Service Layer Design
* Domain Separation

---

# Project Structure

```text
finexa-ai-services/
│
├── api/
│   └── routes.py
│
├── domain/
│   └── models.py
│
├── services/
│   ├── chat_service.py
│   ├── parser_service.py
│   ├── receipt_service.py
│   ├── stt_service.py
│   ├── admin_metrics.py
│   └── shared_ai.py
│
├── config.py
├── main.py
├── requirements.txt
└── README.md
```

---

# Architecture

```mermaid
flowchart LR

User --> FastAPI

FastAPI --> OCR
FastAPI --> STT
FastAPI --> ChatAgent
FastAPI --> TransactionParser

OCR --> Gemini
STT --> Gemini
ChatAgent --> Gemini
TransactionParser --> Gemini

ChatAgent --> ToolCalling

ToolCalling --> FinexaAPI
TransactionParser --> FinexaAPI
```

---

# Screenshots

## Chat Agent

![Chat Agent](docs/images/chat-agent.png)

---

## OCR Receipt Processing

![OCR](docs/images/OCR%20Receipt.png)

---

## Speech-to-Text

![STT](docs/images/voice-ledger.png)

---

## Generated Transactions

![Transactions](docs/images/transactions-table.png)

---

# Installation

Clone the repository:

```bash
git clone https://github.com/NA7RAWY/finexa-ai-services.git
```

Move into the project:

```bash
cd finexa-ai-services
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
uvicorn main:app --reload
```

---

# API Endpoints

## Chat Assistant

```http
POST /chat
```

---

## Speech-to-Text

```http
POST /stt
```

---

## OCR Processing

```http
POST /receipt
```

---

## Transaction Parsing

```http
POST /parse
```

---

# Future Improvements

* Advanced Financial Insights
* Multi-language Support
* Personalized Budget Recommendations
* Spending Forecasting
* Financial Goal Tracking
* Analytics Dashboard Integration

---

# Author

Mahmoud Elnahrawy

AI Engineer

* GitHub: https://github.com/NA7RAWY
* LinkedIn: https://www.linkedin.com/in/nahrawy/

---

# License

This project is intended for educational, research, and portfolio purposes.
