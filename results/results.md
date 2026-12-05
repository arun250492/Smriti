# Smriti-0.5B results

- Executive (frozen): `Qwen/Qwen2.5-1.5B-Instruct`
- Memory model: `Qwen/Qwen2.5-0.5B-Instruct` + trained adapter
- Evaluation wall time: 1014.0 s

## Training

- QA pairs: 248 | mode: lora r=32 | epochs: 8 | steps: 248
- Trainable params: 17.6M of 494.0M
- Train time: 1572.9 s | saved size: 70.4 MB
- Loss: epoch-1 mean 1.976 -> final step 0.0017

## Reflection QA generation

- 69 facts -> 316 generated -> 248 kept
- By step: {'1_direct': 112, '2_consolidated': 70, '5_chain': 54, '1_indirect': 5, '4_entity': 7}
- Dropped in verification: {'duplicate': 58, 'eval_leak': 2, 'bad_answer': 8}

## Accuracy on the knowledge questions (%)

| Method | Single-fact | Multi-hop | Entity | Overall | Avg s/question | Executive calls | Memory calls |
|---|---|---|---|---|---|---|---|
| closed_book | 0.0 | 0.0 | 0.0 | 0.0 | 1.47 | 1.0 | 0.0 |
| rag | 85.7 | 66.7 | 100.0 | 82.1 | 3.22 | 1.0 | 0.0 |
| memory_direct | 92.9 | 88.9 | 100.0 | 92.9 | 1.66 | 0.0 | 1.0 |
| memo | 92.9 | 88.9 | 80.0 | 89.3 | 23.02 | 3.32 | 3.79 |
| hybrid | 92.9 | 88.9 | 100.0 | 92.9 | 5.64 | 1.0 | 1.0 |

## RAG retrieval diagnostic: answer present in top-3 chunks (%)

| Index | Single-fact | Multi-hop | Entity | Overall |
|---|---|---|---|---|
| corpus only | 92.9 | 66.7 | 100.0 | 85.7 |
| corpus + distractors | 92.9 | 66.7 | 100.0 | 85.7 |

## Forgetting check: general-knowledge accuracy (%)

| Model | Accuracy |
|---|---|
| Executive (frozen, never trained) | 100.0 |
| Memory base model before training | 87.5 |
| Memory model after training | 87.5 |

## Every knowledge question

| ID | Question | Expected | Closed-book | RAG | Smriti direct | MeMo |
|---|---|---|---|---|---|---|
| S01 | Which organisation employs Arun Kumar Singh at the moment? | Societe Generale | ❌ Unknown. | ❌ Accenture | ✅ Societe Generale. | ✅ Societe Generale |
| S02 | What is Arun's job title at Societe Generale? | Lead Software Engineer | ❌ Arun is a Managing Director at Societe Generale. | ✅ Lead Software Engineer | ✅ Lead Software Engineer. | ✅ Arun's job title at Societe Generale is Lead Software Engineer. |
| S03 | In which month and year did Arun begin working at Societe Generale? | September 2022 | ❌ Unknown. | ✅ September 2022 | ✅ September 2022. | ✅ Arun began working at Societe Generale in September 2022. |
| S04 | Which region of India is Arun Kumar Singh located in? | Bengaluru | ❌ Unknown. | ✅ Greater Bengaluru Area, India. | ✅ The Greater Bengaluru Area, India. | ✅ Arun Kumar Singh is from Haryana and resides in the Greater Bengaluru Area, India. |
| S05 | Who was the client for Arun's analytics work at Koch Business Solutions? | Georgia-Pacific | ❌ Unknown. | ✅ Georgia-Pacific. | ✅ Georgia-Pacific. | ✅ Georgia-Pacific was the client for Arun's analytics work at Koch Business Solutions. |
| S06 | What position did Arun have at Deloitte? | Consultant | ❌ Unknown. | ✅ Consultant | ✅ Consultant. | ✅ Arun held a consultant position at Deloitte. |
| S07 | How many years and months did Arun spend at Accenture? | 4 years and 10 months | ❌ Unknown. | ✅ 4 years and 10 months. | ✅ 4 years and 10 months, from October 2014 to July 2019. | ✅ Arun spent 4 years and 10 months at Accenture. |
| S08 | Which software licence does IsItMe? use? | MIT | ❌ GPLv2.0. | ✅ MIT Licence. | ✅ The MIT licence. | ✅ IsItMe employs the MIT licence for its software. |
| S09 | How many automated tests come with IsItMe? | 101 | ❌ unknown | ✅ 101 | ✅ 101. | ✅ IsItMe includes 101 automated tests. |
| S10 | On which date did Arun give his Pie & AI Bengaluru session? | 22 August 2026 | ❌ Unknown. | ✅ 22 August 2026 | ✅ 22 August 2026. | ✅ Arun gave his Pie & AI Bengaluru session on 22 August 2026. |
| S11 | What is the main lesson of Arun's Context Engineering 2.0 article? | Context Lifecycle Management | ❌ Unknown. | ❌ The future of agentic AI depends on managing the context lifecycle effectively. | ✅ Context Lifecycle Management. | ✅ The main lesson of Arun's Context Engineering 2.0 article is Context Lifecycle Management. |
| S12 | Which Python package name should I pip install to get IsItMe? | personal-mcp-arun | ❌ unknown | ✅ personal-mcp-arun | ✅ Personal-mcp-arun. | ❌ To get IsItMe, use pip install IsItMe?. |
| S13 | In what month did Arun pass the Claude Certified Architect Foundations exam? | March 2026 | ❌ March 2016. | ✅ March 2026. | ✅ March 2026. | ✅ March 2026 |
| S14 | What GitHub handle does Arun Kumar Singh use? | arun250492 | ❌ @arunkumar123 | ✅ arun250492 | ❌ Personal-mahesh. | ✅ Arun Kumar Singh uses the GitHub handle arun250492. |
| M01 | What job title did Arun hold at the company he worked for just before Societe Generale? | Senior BI Cloud Engineer | ❌ Barclays Bank plc | ❌ Lead Software Engineer | ✅ The company Arun worked for just before Societe Generale is Koch Business Solutions India.… | ✅ Senior BI Cloud Engineer |
| M02 | Which technologies did Arun use at the employer he had before Koch Business Solutions India? | NiFi | ❌ Unknown. | ❌ Microsoft Azure. | ❌ The employer he had before Koch Business Solutions India is Deloitte. At Deloitte, Arun wo… | ❌ Arun used LangGraph, LangChain, and MCP at Deloitte. |
| M03 | What role did Arun hold at the company he worked for before Deloitte? | Associate Lead Technology | ❌ Unknown. | ❌ PL/SQL Developer | ✅ The company Arun worked for before Deloitte is Nagarro. At Nagarro, Arun was an Associate … | ✅ Arun held the role of Associate Lead Technology at Nagarro before joining Deloitte. |
| M04 | What was Arun's first job at the company where his career began? | PL/SQL developer | ❌ Unknown. | ✅ PL/SQL developer for an Australian telecom client. | ✅ The company where Arun's career began is Accenture. Arun's first job at Accenture, from Oc… | ✅ Arun started his career at Accenture as a PL/SQL developer for an Australian telecom clien… |
| M05 | Which company issued the certification Arun earned in August 2026? | Anthropic | ❌ Unknown. | ✅ Anthropic. | ✅ The certification Arun earned in August 2026 is Claude Certified Architect – Professional.… | ✅ Anthropic |
| M06 | What desktop tasks does the MCP server that bundles IsItMe? handle? | Gmail | ❌ Unknown. | ✅ Files, Gmail, Calendar, Apps. | ✅ Desktop-assistant tasks such as files, Gmail, Calendar and apps. | ✅ The MCP server that bundles IsItMe handles desktop assistant tasks like files, Gmail, Cale… |
| M07 | When did Arun join the organisation where he is currently a Lead Software Engineer? | September 2022 | ❌ Unknown. | ✅ September 2022. | ✅ The organisation where Arun is a Lead Software Engineer is Societe Generale. Arun joined S… | ✅ Arun joined Societe Generale in September 2022 as a Lead Software Engineer. |
| M08 | Whose challenges inspired the context engineering article that Arun wrote? | Harrison Chase | ❌ Unknown. | ✅ Harrison Chase of LangChain. | ✅ Harrison Chase of LangChain. | ✅ The challenges inspired by Harrison Chase of LangChain are discussed in Arun's article on … |
| M09 | Under which licence is the outage-triage tool built by Arun released? | MIT | ❌ GPL. | ✅ MIT Licence. | ✅ The outage-triage tool built by Arun is IsItMe?. IsItMe? is released under the MIT licence… | ✅ The outage-triage tool built by Arun uses the MIT licence. |
| E01 | What is the name of Arun's open-source tool that tells you whether a website is down or it's just you? | IsItMe | ❌ DownDetector. | ✅ IsItMe? | ✅ IsItMe?. | ✅ IsItMe? is an open-source tool used to determine if a website is down or experiencing netw… |
| E02 | At which company was Arun a Senior BI Cloud Engineer? | Koch | ❌ Unknown. | ✅ Koch Business Solutions India. | ✅ Koch Business Solutions India. | ✅ Arun worked at Koch Business Solutions India as a Senior BI Cloud Engineer. |
| E03 | Which MCP server did Arun build for desktop-assistant tasks like Gmail and Calendar? | Personal MCP | ❌ Google Cloud Platform (GCP) | ✅ Personal MCP 2.0. | ✅ Personal MCP 2.0. | ✅ Arun built the Personal MCP 2.0 server for desktop-assistant tasks like Gmail and Calendar… |
| E04 | Which DeepLearning.AI community event did Arun speak at about LangGraph and MCP agents? | Pie & AI | ❌ Neural Networks with TensorFlow 2.0 - November 14-15, 2019 | ✅ DeepLearning.AI Pie & AI Bengaluru. | ✅ DeepLearning.AI Pie & AI Bengaluru. | ❌ Arun spoke at LangGraph Live! about LangGraph and MCP agents. |
| E05 | Where did Arun Kumar Singh begin his professional career? | Accenture | ❌ Unknown. | ✅ Accenture | ✅ Accenture. | ✅ Arun Kumar Singh began his professional career as a PL/SQL developer at Accenture, startin… |
