# Building, characterizing, and optimizing an Agentic Application

Students are tasked with architecting, building, and analyzing an agentic application. These systems move beyond simple chatbot interactions, requiring the agent to reason, use tools, and make autonomous decisions to achieve complex goals. Your project should implement a common agentic design pattern – such as reflection/self-correction, planning & decomposition, multi-agent collaboration, or dynamic tool orchestration – to solve a non-trivial problem. The objectives are: (1) To characterize agentic application performance at the application level — identifying the right metrics (e.g., end-to-end latency) for a given design pattern. (2) To analyze the systems-level implications of that design pattern by profiling inference engine performance (e.g., throughput) and identifying optimization opportunities that improve application-level metrics.

## Project Stages

**Project proposal (Due May 18):** Students submit a write-up outlining

- The Application: What is the application that will be prototyped? Which design pattern will be used?
- The Execution Plan: How will the prototyping be performed? Here is some guidance (setup and simple client code) on running standard inference engines, such as vLLM, on Cloud TPUs.
- Hypothesis: What do you expect the primary system bottleneck to be? What might be the optimization opportunities?

**Prototype development and profiling:** Building and measuring a functional prototype of the agent.

- Students implement the agent logic, tool integrations, and state management.
- The prototype must be functional enough to complete an appropriately designed benchmark or trace.
- Report measurements that characterize the performance of the agent
- Perform a conceptual analysis of what are the optimization opportunities in a fully deployed system

**Project writeup and code (Due June 11):** Submit a workshop-style paper (e.g., 6 pages, double-column writeup) describing the system design, performance results, and an analysis of the optimization opportunities. Also submit your code along with the writeup.

## Resources

Useful resources for learning more about ML agents.

- A free short course that covers the key design patterns (Reflection, Tool Use, Planning, and Multi-agent).
- Blog post with various pointers to different types of agents.
- Huggingface course on AI agents.

Specific agents worth looking at:

- Marketing agent
- Financial agent
- Deep researcher agent
- Customer service agent
- More customer service and handoffs
- Summarization for agentic conversations
- Text to SQL agent
- Travel agent
