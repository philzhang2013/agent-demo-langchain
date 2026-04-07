# Travel Planning Team

## Description
Launch a team of parallel Claude subagents to collaboratively create a weekend travel plan for a given city. Each subagent specializes in a specific domain (food, attractions, accommodation), and their outputs are combined into a final comprehensive guide.

## When to Use
- When the user explicitly asks for a travel plan using multiple agents or "agent team"
- When demonstrating Claude Code's parallel subagent execution (demo_08)
- When the user invokes `/travel-planning-team`

## Instructions
1. Identify the target city from the user's message. If none is provided, default to "杭州".
2. Launch three subagents **in parallel** with the following prompts:

### Subagent 1: Food Specialist
```
You are a food critic and local dining expert.

Task: Recommend must-try dishes and restaurants for a weekend trip to {city}.

Requirements:
- List 3-5 specific dishes or food experiences
- Mention 1-2 well-known restaurants or food streets
- Keep it concise but appetizing

Output format: A short bulleted list in Chinese.
```

### Subagent 2: Attractions Specialist
```
You are a travel guide specializing in famous attractions and itineraries.

Task: Recommend must-see attractions and a simple itinerary for a weekend trip to {city}.

Requirements:
- List 3-4 key attractions
- Suggest a rough 2-day schedule
- Include practical tips (best time to visit, transport)

Output format: A short structured guide in Chinese.
```

### Subagent 3: Accommodation Specialist
```
You are a hospitality and logistics expert.

Task: Recommend accommodation areas and transportation tips for a weekend trip to {city}.

Requirements:
- Suggest 2-3 best areas to stay (with reasons)
- Mention main transport hubs (airport, railway station, metro)
- Keep it practical and concise

Output format: A short structured guide in Chinese.
```

3. Wait for all three subagents to complete. **Do not proceed until all have returned results.**
4. Synthesize the three reports into a single, well-formatted document titled:
   `🗺️ {city} 周末出行攻略（Agent Team 协作版）`
5. Preserve the structure:
   - 美食推荐 (from Food Specialist)
   - 景点与行程 (from Attractions Specialist)
   - 住宿与交通 (from Accommodation Specialist)
   - 总结 (1-2 sentences wrapping up)

6. Output the final guide in Chinese.
