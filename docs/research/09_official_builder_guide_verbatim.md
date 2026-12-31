# 09 · Official Builder Guide, Rate Limits & FAQ (Verbatim)

- **Source PDF:** https://cdn.cerebralvalley.ai/build-the-future-with-the-gemini-api-builder-guide-cca7e3317d3ed8be.pdf
- **Extracted:** December 31, 2026 via `pdftotext - -`
- **Portal:** https://cerebralvalley.ai/events/~/e/gemini-new-year-hackathon/details

---

Build the future with the Gemini API (free
tier guide)
This guide is for solo builders and teams of up to four entering Build the future with the Gemini
API, hosted with Cerebral Valley. Built around "Build something to benefit humanity," this New
Year Virtual Hackathon puts the Gemini API first. Start small or go big: a handy tool for one
person, a smarter way to work, or a bold new idea all count. Apps, agents, and tools of any size
are welcome with Google AI Studio, Google Antigravity, or whatever tools you already love.
This 11-day, two-weekend sprint opens Thursday, December 31, 2026, at 9:00am Pacific Time
and closes Sunday, January 10, 2027, at 11:59pm Pacific Time. Judging runs January 11 to 14
ahead of our Friday, January 15, Winners Demo Livestream. All dates outside launch and close
are subject to change. Join Discord for live help and our Wednesday, January 6, unblock
session. No free build-window credits are issued; teams are welcome to use the paid tier at
their own discretion. Every limit and link below was checked against official Gemini API
documentation on December 28, 2026.

New to building? Start here
You do not need prior coding experience to ship a real app in 11 days across two weekends.
Open Google AI Studio, describe your idea in plain English, and publish a live link on Starter Tier
with no credit card required.
Want a quick guided warm-up first? Try the Google AI Professional Certificate on Coursera.
Over 1.9M learners have enrolled across eight short courses in roughly eight hours, including
hands-on app building and deployment in Google AI Studio.

What is free and what is paid only
Several flagship models are free to use on the Gemini API right now, while a few specialized
models require a paid billing account.
Category

Free tier

Paid tier only

Reasoning and
coding

Gemini Helium, Hydrogen, 3.8 Flash, 3.5 Flash-Lite

Gemini Carbon, Gemini
Neon

Live voice and video

Gemini Live 1, Live Duplex 1, 4 Live, Live Translate

None in this group

Speech and audio

Gemini Transcribe 1, Transcribe Live 1, 3.8 Flash TTS

Lyria 4 music models

Category

Free tier

Paid tier only

Routing and images

Gemini Decision 2, Decision 1, Embedding 2, Gemma 4

All Nano Banana image
models, Omni Flash

Published free-tier caps are listed for selected models on the official rate limits page:
●​
●​
●​
●​

Gemini Decision 2 and Decision 1 allow 200 requests per minute and 10,000 per day
Gemini Transcribe 1 allows 30 requests per minute and 300 per day
Gemini Live 1 allows 5 requests per minute, 20 per day, and 5 concurrent sessions
Gemini Live Duplex 1 allows 5 requests per minute, 5 per day, and 1 active session

Exact limits for Gemini Helium, Hydrogen, and Flash models vary by project and tier. Open the
Google AI Studio rate limits page to inspect your live quotas.
Do not call deprecated models. As of December 15, 2026, new projects cannot call Gemini 4
Argon. Gemini 2.5 Flash and Gemini 2.5 Pro are also deprecated. Use Gemini Helium or Gemini
3.5 Flash-Lite instead.

How rate limits work
The Gemini API checks every call against three dimensions at the same time. Exceeding any
single one returns an HTTP 429 resource exhausted error.
Limit

What it counts

When it resets

Requests per minute

Total API calls sent in 60 seconds

Every minute

Tokens per minute

Total input tokens, including cached tokens

Every minute

Requests per day

Total API calls in one calendar day

Midnight Pacific Time

Rate limits are enforced per Google Cloud project, not per API key. Generating five keys inside
one project shares the exact same pool. Cached input tokens still count one-for-one toward
tokens per minute.
If you build in the European Economic Area, the United Kingdom, or Switzerland, both free and
paid tiers are available across many countries. Check the available regions page if you see
access errors. Some new projects also need quick project verification before using the free tier.

Eight habits to avoid hitting limits
Most builders hit rate limits because of app loops during development, not real user traffic.
Follow these eight habits from day one:

1.​ Add exponential backoff with random jitter on HTTP 429 and 503 responses instead of
retrying right away.
2.​ Separate your hackathon Google Cloud project from any production app or existing
Antigravity workspace.
3.​ Route simple checks and classification to Gemini Decision 2 or 3.5 Flash-Lite, saving
Helium for hard steps.
4.​ Debounce text boxes and button clicks so users do not fire a call on every keystroke.
5.​ Cache test outputs locally while styling your interface so you do not re-run identical
prompts.
6.​ Set a lower thinking level during rapid iteration, and raise it only when output quality
needs it.
7.​ Run Gemma 4 locally with open weights for unlimited offline experiments and zero API
rate limits.
8.​ Record a clean 60 to 120 second demo video so judges can evaluate your app even
during traffic spikes.
Note that HTTP 4xx and 5xx errors still count against your quota even though they fail. Under
the Gemini API Terms of Service, Google may use free-tier prompts and outputs to improve its
products, so avoid sending personal or confidential data.

Publishing your free-tier app
You can publish up to 10 full-stack Cloud Run apps directly from Google AI Studio without
adding a billing card. A Google Cloud Starter Tier project gives each app a free AI Studio
subdomain, runs up to one instance, and scales to zero when idle. Workspace, Education, and
Nonprofit accounts, active or prior paid billing accounts, and new accounts without enough
activity history are ineligible for Starter Tier. Use a personal Gmail account or link a paid Cloud
project instead. Read the AI Studio publishing guide for full details.

Paid models and rate limits
This guide explains how paid billing, usage tiers, and spend caps work in Google AI Studio and
the Gemini API. No free build-window credits are issued for Build the future with the Gemini
API. You do not need to pay to enter. Solo builders and teams of up to four are welcome to use
the paid tier at their own discretion. Upgrade only if you want higher limits, paid-only models
like Gemini Carbon or Nano Banana 3, or paid-tier data terms.

Prepay, postpay, and usage tiers
Many new Google AI Studio accounts use Prepay billing, where you add funds before making
calls. Existing accounts may use Postpay billing through Google Cloud. Your project upgrades
automatically once your billing account meets the threshold below.
Tier

Prepay rule

Postpay rule

Monthly cap

Tier 1

Minimum purchase, usually $5

Active linked billing account

$250

Tier 2

Add $100 total, no wait

Paid $100 plus 3 days

$2,000

Tier 3

Add $1,000 total, no wait

Paid $1,000 plus 30 days

$20,000 to
$100,000+

On Prepay, funds count toward your tier as soon as payment clears, with no waiting period.
Card payments usually clear immediately, while bank transfers can take several days. Moving
from free to Tier 1 is typically instant, and later tier upgrades usually appear within 10 minutes.
If your Prepay balance reaches $0, Gemini API calls stop immediately across every project on
that billing account. Projects do not drop back to the free tier automatically. Add funds to
resume, or disable billing on a project to return it to the free tier.

Rolling spend limits and spend caps
In addition to per-minute and daily limits, paid accounts enforce a rolling 10-minute spend limit
to stop runaway loops. Tier 1 caps spend at $10 per 10 minutes. Tiers 2 and 3 cap spend at
$200 per 10 minutes.
Toward that 10-minute spend limit, cached input tokens count at their discounted cached rate.
Hitting the limit returns an HTTP 429 resource exhausted error. Wait briefly, trim context size or
output length, and retry.
You can also set an experimental monthly spend cap per project on the Google AI Studio spend
page. Billing data carries roughly a 10-minute lag, so fast bursts or long agent runs can slightly
overshoot a cap before traffic pauses.

Four billing details that catch builders out
Read these four notes before linking a payment card:
●​ the $300 Google Cloud Free Trial and Welcome credits do not apply to the Gemini API
●​ Prepay accounts stop all Gemini API calls across linked projects the moment your
balance hits $0
●​ eligible Google Cloud billing credits only apply while a small positive Prepay balance
stays active
●​ Google AI Studio stays free unless you link a paid API key, which bills AI Studio usage to
that key
Check your monthly tier limit before running heavy agent workloads, because Tier 1 caps
spend at $250 per month while Tier 2 allows $2,000. If you outgrow a free Starter Tier app,
upgrade the project in place through the Google Cloud Console with zero downtime. Click
Upgrade database in Firebase Console as well if your app uses Firestore. Custom domains
require a paid Cloud project; see the AI Studio custom domains guide and official billing
documentation.

Using existing Google AI Pro and Ultra
subscriptions
Paid Google AI Pro at $19.99 per month and Google AI Ultra at $99.99 or $199.99 expand
Google AI Studio web and Google Antigravity quotas. That web subscription quota does not
directly cover external Gemini API billing or paid API agents.
However, eligible personal Gmail primary subscribers can claim recurring monthly Google
Developer Program credits directly inside Google AI Studio using the monthly credits claim
guide:
●​ Google AI Pro includes $10 per month in Gemini API credits
●​ Google AI Ultra 5x includes $40 per month in Gemini API credits
●​ Google AI Ultra 20x includes $100 per month in Gemini API credits
Claimed credits work on any paid Gemini API key, accumulate month-to-month, and stay valid
for 12 months per monthly grant.
On Prepay billing, accounts need an initial paid Prepay deposit (usually $5) and a positive
balance before promotional credits apply. Promotional credits spend first, and pause if your
paid Prepay balance hits $0. Google Workspace, Education, Business accounts, family plan
members, Google AI Plus, and free trials are ineligible. Consumer Google One AI credits do not
apply to Google AI Studio or Gemini API billing; see the Google AI plans guide.

Key paid model prices and rate limits
All token prices below are standard paid-tier rates in US dollars per 1 million tokens, as of
December 28, 2026. Thinking tokens and internal tool declarations count as billed tokens.
Check the official pricing page for the full list.
Model

Paid price

Tier 1 note

Gemini Carbon

$4.00 in, $20.00 out

Check live limits in AI Studio

Gemini Neon

$3.00 in, $15.00 out

Check live limits in AI Studio

Gemini Helium or Hydrogen

$1.50 in, $7.50 out

Also on free tier

Gemini 3.5 Flash-Lite

$0.30 in, $2.50 out

Also on free tier

Gemini Decision 2

$0.10 in, no output cost

4,500 RPM, 150,000 RPD

Nano Banana 3

$0.0336 (1K) to $0.113 (4K)

100 RPM, 1,000 RPD

Lyria 4

$0.10 per song

150 RPM, 500 RPD

Gemini Omni 1.2 Flash

$1.50 in, $12.00 video out

8 RPM, 40 RPD

Stretching your budget further
Three built-in features cut costs without hurting quality:
1.​ Use automatic implicit caching on Gemini 4 models instead of calling manual caching
endpoints.
2.​ Send offline data prep, labeling, or evaluation jobs through the Batch API for 50% off
standard cost and a separate rate-limit pool.
3.​ Match thinking level to the task, reserving high or extra-high reasoning for the hardest
steps.
Paid tiers also use Google's Paid Services data terms, meaning prompts and outputs are not
used to improve Google products. Once at least one project has billing enabled, your AI Studio
prompts are covered by those same terms.

Frequently asked questions
These answers cover common questions from past online Gemini hackathons. Teams can
include up to four people across this 11-day, two-weekend sprint. It opens Thursday, December
31, 2026, at 9:00am Pacific Time and closes Sunday, January 10, 2027, at 11:59pm Pacific Time.
Join Discord for our Wednesday, January 6, unblock session, ahead of January 11 to 14 judging
and the Friday, January 15, Winners Demo Livestream. All dates outside kickoff and close are
subject to change. Eight cash winners share $50,000 USD in cash prizes after one judging pass.
Any eligibility or submission summary below is governed by the final Official Rules on the event
page.

Tools, building, and submissions
Do I need to know how to code?
No. Anyone can be a builder, whether this is your first project or your hundredth. Describe your
idea in plain English inside Google AI Studio to prototype and publish a live app on Starter Tier
with no credit card needed.
For a guided warm-up, take the Google AI Professional Certificate on Coursera. It includes
eight courses in roughly eight hours across 13 languages for 1.9M+ learners, with hands-on app
building in Google AI Studio. Its three-month no-cost Google AI Pro trial does not include
monthly $10 API credits. The Gemini API free tier works immediately with no card.

What kinds of projects are you looking for?
Build something to benefit humanity with the Gemini API. Start small or go big: a handy tool for
one person, a smarter way to work, or a bold new idea all count. Apps, agents, and tools of any
size are welcome, setting the direction for ambitious ideas in 2027.
Three optional focus areas guide inspiration without locking tracks: science and discovery (no
clinical or medical advice), the future of work, and communities and daily life. Judges score
40% technical execution, 25% potential impact, 20% innovation and wow factor, and 15%
presentation and demo. Five flexible $2,000 Honorable Mentions spotlight standouts across
any focus area or open build.

Can I use whatever tools I already love?
Yes, build your way with whatever tools you already love. First-party Google options include
Google AI Studio, Google Antigravity, Gemini API CLI, Firebase, Stitch, Gemini Notebook, and
Google Flow. Friendly third-party examples include VS Code, GitHub, Vercel, Supabase,
Cloudflare, LangChain, PydanticAI, LiveKit, Browser Use, Browserbase, OpenCode, Amp, and

Docker. Your submitted project must be powered by the Gemini API, and any third-party tools
are examples only (not official sponsors).

Can I use Gemma models for offline or on-device features?
Yes. Pair the Gemini API in the cloud with Gemma 4 for offline fallback, on-device speed, or
hybrid features. Your submitted project still needs to call the Gemini API at runtime so cloud
intelligence stays at the core.

Should I use Gemini Notebook or File Search for my app?
Use Gemini Notebook as a free research companion to digest papers, docs, and specs while
planning your build. Students and educators can also explore the Gemini Notebook education
guide. For programmatic document retrieval inside your running hackathon app, use File
Search on the Gemini API instead.

Can I submit an app that does not call the Gemini API at runtime?
Check the final Official Rules, but plan for your finished app to call the Gemini API at runtime.
Using Gemini only as a code editor to build a static app without Gemini API capabilities does
not qualify.

Can I use Vertex AI, a third-party router, or a mobile app?
Check the final Official Rules for exact endpoint eligibility. We recommend calling the Gemini
API directly with an API key created in Google AI Studio and the official Google GenAI SDK.
Mobile apps, web apps, and custom backends are welcome when you include a working link
and clear setup instructions.

How do I protect my API key when judges test my live app?
Never put your API key in public browser code or commit it to GitHub. Note that the Gemini API
rejects unrestricted standard API keys; always use AI Studio Authorization keys or restricted
keys per the API key security guide.
Route requests through a server backend such as the AI Studio full-stack runtime. Mint
Ephemeral Tokens for browser Live API sessions, or enable Firebase App Check on Android.
Record a clear 60 to 120 second demo video as your primary showcase. For videos over two
minutes, judges will only watch the first two minutes to be fair to all teams.

Do I have to post on social media to enter?
No. Building in public is strongly encouraged for feedback and daily spotlights, and it does not
affect judging. You do not need a social media account or any public posts to enter or win.

If you choose to share online, name Build the future with the Gemini API and note clearly that it
is a contest entry. No hashtags are needed. Likes, reposts, and follower counts never affect
judging, and free-tier and paid-tier builds are judged equally.

Eligibility, IP, and prizes
Who is eligible?
Entrants must have reached the age of majority in their jurisdiction of residence (at least 20
years old in Taiwan) with internet access. Solo builders and teams of up to four appoint one
authorized Representative and warrant employer consent when acting within work scope.
Multiple unique entries are allowed, with a maximum of one prize per project.
The contest is void in Italy, Quebec, Crimea, Cuba, Iran, Syria, North Korea, Sudan, Belarus,
Russia, and US-sanctioned territories. Employees, interns, contractors, and agents of Google or
Cerebral Valley (plus immediate family and household members), judges, and government
employees cannot enter. Google Developer Experts can enter this year unless they serve as
judges, and are also welcome as Discord mentors. Check the Official Rules on Cerebral Valley
for complete legal terms.

Who owns my code and project?
You keep 100% ownership of everything you build. By entering, you grant Google and Cerebral
Valley a perpetual, worldwide, royalty-free, non-exclusive license strictly to evaluate your entry
and display it for contest promotion.
Your core project must be original work built newly between December 31, 2026, and January
10, 2027. Standard open-source libraries, authorized third-party APIs, Google AI Studio starter
templates, and local Gemma 4 features are welcome when disclosed in your write-up.

What are the prizes?
Build the future with the Gemini API awards $50,000 USD in total cash prizes across eight
winners in a single judging pass. First place receives $25,000, second place receives $10,000,
third place receives $5,000, and five Honorable Mentions receive $2,000 each. Winners
complete identity verification and tax forms (W-9 or W-8BEN) before payout within 60 days.
Honorable Mentions are flexible showcase picks across science and discovery, the future of
work, communities and daily life, and open builds.

Rate limits and errors
Can I rotate multiple API keys to bypass rate limits?
No. Rate limits apply per Google Cloud project, not per API key. Creating extra keys in the same
project shares one quota pool. Follow the Gemini API Terms of Service and do not create extra
accounts to evade limits.

What if I already use my quota in Antigravity or production?
Create a new, separate Google Cloud project for your hackathon entry. That keeps your
hackathon traffic isolated from any production app or existing workspace quota.

Why did I get a 429 error when my request count looks low?
An HTTP 429 resource exhausted error fires when any single limit trips. Check input tokens per
minute, daily requests, concurrent Live sessions, and the paid 10-minute spend limit on the AI
Studio rate limits page. Daily counters reset at midnight Pacific Time.

Why am I seeing 503 or 403 errors?
An HTTP 503 means temporary service overload; pause briefly and retry with exponential
backoff. An HTTP 403 usually means an API key restriction, a disabled API, or an unsupported
region. It can also happen when calling a deprecated model such as Gemini 4 Argon from a
new project.

Am I charged for failed or blocked requests?
No. HTTP 4xx and 5xx errors and prompts blocked before generating a reply are not billed.
However, failed requests still count against your rate limits, so avoid tight retry loops.

Billing and privacy
Do I get free credits, or do I have to pay?
No free build-window credits are issued. You do not need to pay to enter and can build on the
free tier. Solo builders and teams of up to four are welcome to use the paid tier at their own
discretion and cost. Free-tier apps can also be published on a Google Cloud Starter Tier
project without billing.

Can I use my existing Google AI Pro or Google AI Ultra
subscription?
Yes for coding and prototyping. You can use existing Pro or Ultra quotas in Google Antigravity,
including desktop, web, extensions, and Antigravity CLI. Your subscription also works in the
Google AI Studio web interface, the Gemini app, and Gemini Notebook. Consumer Pro and
Ultra login on legacy Gemini CLI ended on June 18, 2026, in favor of Antigravity CLI. Personal
Google AI Ultra subscribers can also use the third-party coding tools pilot, which runs through
January 9, 2027, covering almost the entire December 31 to January 10 sprint through Saturday,
January 9.
Web subscription quota does not directly pay for external Gemini API calls. Eligible personal
Gmail primary subscribers can claim monthly Gemini API credits inside Google AI Studio using
the monthly credits claim guide. Grants are $10 per month on Pro, $40 on Ultra 5x, and $100 on
Ultra 20x. Claimed credits require an initial paid Prepay deposit (usually $5) and a positive paid
balance. Workspace, Education, Business, family members, AI Plus, and free trials are ineligible.
Consumer Google One AI credits do not apply either; see the Google AI plans guide.
Regardless of the tools you use while coding or prototyping, your submitted running app itself
must call the Gemini API with a Gemini API key. Entry is free on the free tier, or teams may use
the paid tier at their own discretion.

Can I use the $300 Google Cloud Free Trial credit?
No. Starting March 2026, Google Cloud Free Trial and Welcome credits cannot be used for the
Gemini API or Google AI Studio.

Why did deploying to Cloud Run ask for billing?
Google Cloud Starter Tier lets you publish up to 10 full-stack Cloud Run apps free from AI
Studio on AI Studio subdomains without a card. However, Workspace, Education, and Nonprofit
accounts, active or prior paid billing accounts, and new accounts without enough activity
history are ineligible for Starter Tier.
If you hit a billing prompt, switch to a personal Gmail account or link a paid Cloud project.
Custom domains, Firebase Storage, Secret Manager, and custom IAM also require a paid
project. Starter Tier projects do not appear on AI Studio's Projects page. Upgrade in place
through the Google Cloud Console, and click Upgrade database in Firebase Console if using
Firestore. See the AI Studio publishing guide for full steps.

Are my prompts used to train or improve Google models?
On the free tier, Google may use prompts and outputs to improve products under the Terms of
Service. On the paid tier, prompts are not used to improve products. Enabling billing on at least
one project also brings your AI Studio prompts under Paid Services terms.

More guides and the Google AI stack
These guides help you go from idea to deployed app for Build the future with the Gemini API.
Everything shipped across the Google AI stack including the Gemini API and Google AI Studio,
Google Antigravity in 2026 is now in your hands. Anyone can be a builder, whether this is your
first project or your hundredth. Start in Google AI Studio or Google Antigravity, or bring tools
you already love.

Five steps from idea to production app
Follow this five-step path to move cleanly from research to a live, secure app during the 11-day,
two-weekend sprint:
1.​ Understand and research: drop papers, PDFs, or local docs into Gemini Notebook to
digest the problem fast, or skim what is vibe coding and the Google AI Professional
Certificate.
2.​ Plan and prototype: open Google AI Studio with Plan Mode, remix starter templates,
turn a sketch into code via drawing to app, or design screens in Google Stitch.
3.​ Connect APIs and the Google stack: build on the Interactions API, add one-click free
Google Maps or full-stack Firebase, and pair local Gemma 4 for offline features.
4.​ Test, check limits, and set spend caps: inspect quotas in the rate limits guide, rely on
implicit caching, and set a project spend cap in AI Studio billing if upgrading.
5.​ Publish, secure, and share: keep keys server-side per the API key security guide, deploy
up to 10 apps free via the AI Studio publishing guide, and sync with GitHub.
When your app grows after the hackathon, follow the Google Cloud migration guide using the
exact same SDK and Interactions API.

2026 Wrapped: what you can build with
Every area below is live today and tagged by API tier. Check the tier column to see what runs
free versus what needs a paid account.
2026 capability

Build ideas

Tier

Gemini Helium and 3.8 Flash

Fast daily agents, video helpers, and 1M-context apps

Free and paid

Gemini Decision 2

Instant 143ms rubric scoring, routing, and filtering

Free and paid

Live 1, Duplex, and Live
Translate

Real-time voice and camera tutors plus speech
translation

Free and paid

Transcribe 1 and 3.8 Flash TTS

Live meeting notes and expressive multi-speaker
audio

Free and paid

2026 capability

Build ideas

Tier

Interactions API and built-in
tools

Stateful agents, File Search, Embedding 2, Search, and
Maps

Free and paid

Google AI Studio Build

Plain-English web, Android, 3D games, XR Blocks, and
10 free deploys

Free (Starter
Tier)

Google Antigravity 2.0 and
DevX tools

Parallel AI coding tools, Gemini API CLI, Skills, and
Docs MCP

Free and paid

Gemma 4 and Robotics ER 2
(preview)

Offline or on-device hybrid features plus spatial
tracking

Free locally /
API

Stitch, Flow, Firebase, Gemini
Notebook

UI design systems, creative workflows, hosting, and
research

Free tiers live

Gemini 4 Neon and Carbon

Heavy coding, deep science, and complex multi-step
reasoning

Paid API only

Nano Banana 3, Lyria 4, Omni
1.2, Veo 3.1

Transparent sprites, SVG layers, custom music, and
short films

Paid API only

Managed Agents, Computer
Use, and Genie 4

Cloud sandboxes, browser automation, and playable
3D worlds

Paid API only

You can also share your 2026 AI Studio Builder Passport to celebrate what you built this year
before kicking off your first project for 2027.

Three optional focus areas and stack guide
Built around "Build something to benefit humanity," apps, agents, and tools of any size are
welcome. Here is how the Gemini API stack maps to our three optional focus areas:
Focus area

What builders make

Gemini API stack

Science and
discovery

Research copilots, simulations,
experiment and data tools, and
learning apps

Gemini Helium, Neon, Carbon, File Search,
Code Execution, Robotics ER 2 (preview)

The future of work

Autonomous agents, developer
tools, workflows, and creative
software

Interactions API, Managed Agents,
Computer Use, Decisions API, Google AI
Studio, Google Antigravity

Focus area

What builders make

Gemini API stack

Communities and
daily life

Accessibility, live translation, local
tools, and offline hybrid apps

Live 1, Duplex 1, Live Translate, TTS, Maps
Grounding, GenMedia, Gemma 4

Science and discovery builds can also add Search Grounding and the Deep Research agent
(avoid clinical or medical-advice tools). Future-of-work builds can pair Tool Retrieval with
Gemini API CLI, Docs MCP, and Skills to move past single-turn chatboxes. Community builds
can combine Transcribe and local Gemma 4 with the Gemini API. Optional paid media models
include Nano Banana 3, Lyria 4, Omni 1.2 Flash, and Genie 4. These areas are guidance rather
than rigid tracks.

Live AI Studio Learn playbooks
Browse the AI Studio Learn hub for hands-on guides verified live on December 28, 2026. Every
guide also serves clean Markdown for AI coding tools by adding .md to any guide URL.
Playbook

What it teaches

Tier

Build with Google Maps

One-click Maps key (100 free calls/day/API) plus Firebase

Free sandbox

Build native Android
apps

Kotlin and Compose in cloud emulator; free Play personal
install

Free

AI UI design tips

Eight practical ways to make AI-built apps look intentional

Free

Build app from drawing

Turn a hand-drawn sketch or mockup into working software

Free

XR Blocks in AI Studio

Spatial 3D, hand tracking, and WebXR web prototypes

Free

YouTube video
summarizer

Pass public YouTube links straight to Gemini for
timestamped analysis

Free and paid

Multimodal File Search

Hosted RAG over PDFs, docs, and images without vector
databases

Free and paid

Gemini Decisions API

Fast yes-or-no, choice, and rubric checks on Gemini
Decision 2

Free and paid

Nano Banana 3 guide

Native transparency, pixel-registered layers, SVG, and 8K
imagery

Paid API

Computer Use guide

Agents that click, type, and navigate real browser interfaces

Paid API

You can also explore agentic video understanding, expressive text to speech, the Gemini API
CLI intro, and Gemini API skills.

Full Google builder stack
Every Google product below is live today and pairs naturally with the Gemini API powering your
submitted project.
Google tool

Builder role

Tier

Google AI Studio

Playground, full-stack web and Android Build mode, 10
free deploys

Free / Starter
Tier

Google Antigravity

Agent-first desktop IDE, CLI, and SDK with Voice Mode

Free / Pro-Ultra

Gemini Notebook

Free research companion to digest papers and specs
before building

Free

Google Maps
Platform

3D maps, Places, Routes, Air Quality, and 500 RPD Maps
Grounding

Free sandbox /
paid

Search Grounding
and YouTube

Live cited web facts and public video channel or URL
analysis

Free quota / paid

Google Stitch and
Google Flow

AI interface design systems plus creative video and music
assets

Free / AI plans

Firebase and Cloud
Run

Firestore database, Auth, App Hosting, App Check, and
serverless hosting

Free tiers / paid

Android AI and XR
Blocks

Native Kotlin mobile apps and open-source 3D spatial web
apps

Free

Colab and Kaggle

Cloud notebooks, public datasets, and prompt
benchmarks

Free tiers live

Gemma 4 and LiteRT

Apache 2.0 open weights and on-device runtime for offline
hybrid features

Free

Google Workspace
and Apps Script

Connect Sheets, Docs, Gmail, Calendar, and Drive
automations to Gemini

Free with
account

Students and educators can also check the Gemini Notebook education overview. First-time
builders can take the Google AI Professional Certificate on Coursera (1.9M+ enrolled, 4.7 stars).

Key highlights and developer setup
Interactions API, Managed Agents, Live API, and security
Start new apps on the Interactions API, the unified default interface for stateful conversations,
background runs, and Managed Agents. Pair it with File Search, Search Grounding, and Maps
Grounding, or build voice-and-camera demos on Live Interactions. Protect keys using the AI
Studio full-stack server runtime, Ephemeral Tokens for browser Live sessions, or Firebase App
Check on Android.

Official repos, Gemini API CLI, and AI coding tools
Use the AI coding tools setup guide, machine-readable docs index, and Gemini API CLI so your
tools pull current Gemini 4 and Helium syntax:

pip install -U google-genai
npm install @google/genai@latest
npx add-mcp "https://gemini-api-docs-mcp.dev"
npx skills add google-gemini/gemini-skills --skill gemini-api-dev

You can also explore the Gemini API Cookbook for ready-to-run reference projects, and join
our Discord community for live support and the Wednesday, January 6, unblock session.

