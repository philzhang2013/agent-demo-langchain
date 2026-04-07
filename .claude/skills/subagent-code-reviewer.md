# Subagent Code Reviewer

## Description
Launch a dedicated code-reviewer subagent to perform thorough code review on project files, especially multi-agent demos. This skill demonstrates Claude Code's subagent orchestration capability.

## When to Use
- When the user wants to review `src/demo_06_multi_agent.py` or any other source file using a subagent
- When demonstrating Claude Code's parallel agent execution (demo_07)
- When the user explicitly asks for a subagent-based code review

## Instructions
1. Identify the target file. If the user does not specify one, default to `src/demo_06_multi_agent.py`.
2. Read the target file fully.
3. Launch the `code-reviewer` agent as a subagent with the following prompt:
   ```
   You are an expert code reviewer. Perform a thorough review of the provided source file.
   Focus on:
   - Code correctness and logic bugs
   - Security vulnerabilities (secrets, injection, unsafe operations)
   - Performance issues and unnecessary complexity
   - Pythonic idioms and PEP 8 compliance
   - Error handling completeness
   - Immutability and side-effect safety
   - Testability and maintainability

   Provide your findings in this structured format:
   1. Overall Assessment (1-2 sentences)
   2. Critical Issues (must fix)
   3. High Priority Suggestions (should fix)
   4. Medium/Low Priority Notes (nice to have)
   5. Positive Highlights (what's done well)
   ```
4. Wait for the subagent to complete.
5. Summarize the subagent's findings in Chinese, preserving the structure above.
6. If the user asks, offer to fix the Critical and High priority issues.
