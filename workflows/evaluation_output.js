const validated = $input.first().json;
const agent = $('AI Agent').first().json;
const trigger = $('When chat message received').first().json;

const traceAvailable = Array.isArray(agent.intermediateSteps);

const steps = traceAvailable
    ? agent.intermediateSteps
    : [];

return [{
    json: {
        execution_id: String($execution.id),
        timestamp: new Date().toISOString(),
        question: trigger.chatInput,
        raw_output: agent.output,
        validated_output: validated.output,
        validation_status: validated.validation_status,
        verified_draft_ids: validated.verified_draft_ids ?? [],
        trace_available: traceAvailable,
        tools_called: validated.tools_called ?? [],
        tool_calls: steps.map(step => ({
            tool: step.action?.tool ?? null,
            input: step.action?.toolInput ?? null,
            observation: step.observation ?? null
        }))
    }
}];