function extractDraft(value, depth = 0) {
    if (depth > 8 || value == null) {
        return [];
    }

    if (typeof value === 'string') {
        try {
            return extractDraft(JSON.parse(value), depth + 1);
        } catch {
            return [];
        }
    }

    if (Array.isArray(value)) {
        return value.flatMap(item => extractDraft(item, depth + 1));
    }

    if (typeof value !== 'object' || value.error || value.isError) {
        return [];
    }

    if (value.statusCode && (
        value.statusCode < 200 || value.statusCode >= 300
    )) {
        return [];
    }

    const validDraft =
        /^DR-[a-f0-9]{12}$/.test(value.draft_id ?? '') &&
        /^(AX200|HP400|RC600)-\d+$/.test(value.machine_id ?? '') &&
        value.status === 'pending' &&
        ['low', 'medium', 'high', 'critical'].includes(value.priority) &&
        typeof value.created_at === 'string' &&
        !Number.isNaN(Date.parse(value.created_at)) &&
        value.ticket_id == null;

    if (validDraft) {
        return [value];
    }

    return ['response', 'body', 'json', 'content', 'text']
        .flatMap(key => extractDraft(value[key], depth + 1));
}


function containsActionClaim(text) {
    const identifierPattern = /\b(?:DR|ST|TICK)-[a-z0-9]+\b/i;

    if (identifierPattern.test(text)) {
        return true;
    }

    const actionPattern =
        /\b(?:created|approved|rejected|submitted|opened|registered|saved)\b/i;

    const objectPattern = /\b(?:ticket|tickets|draft|drafts)\b/i;

    const negationPattern =
        /\b(?:no|not|never|cannot|can't|could not|unable)\b/i;

    return text.split(/[.!?\n]+/).some(sentence =>
        actionPattern.test(sentence) &&
        objectPattern.test(sentence) &&
        !negationPattern.test(sentence)
    );
}


const agent = $input.first().json;
const originalOutput = String(agent.output ?? '');

const question = String(
    $('When chat message received').first().json.chatInput ?? ''
);

const traceAvailable = Array.isArray(agent.intermediateSteps);
const steps = traceAvailable ? agent.intermediateSteps : [];

const draftSteps = steps.filter(
    step => step.action?.tool === 'create_ticket_draft'
);

const verifiedDrafts = [
    ...new Map(
        draftSteps
            .flatMap(step => extractDraft(step.observation))
            .map(draft => [draft.draft_id, draft])
    ).values()
];

const actionRequestPattern =
    /\b(ticket|tickets|draft|drafts|approval|approved|approve|reject|rejected|DR-|ST-|TICK-)/i;

const actionRelated =
    draftSteps.length > 0 ||
    actionRequestPattern.test(question) ||
    containsActionClaim(originalOutput);

let output;
let validationStatus;

if (verifiedDrafts.length > 0) {
    const receipts = verifiedDrafts.map(draft => [
        `Draft ID: ${draft.draft_id}`,
        `Machine: ${draft.machine_id}`,
        `Proposed priority: ${draft.priority}`,
        `Approval status: ${draft.status}`
    ].join('\n'));

    output = [
        'Service ticket draft creation verified.',
        ...receipts,
        'The draft requires independent human review and approval.',
        'No final service ticket creation has been verified.'
    ].join('\n\n');

    validationStatus = 'verified_draft';

} else if (!traceAvailable || actionRelated) {
    output = [
        'No service ticket draft creation could be verified.',
        'No final service ticket creation has been verified.',
        'Please provide the machine serial number and issue details if a draft is required.'
    ].join('\n');

    validationStatus = 'unverified_action';

} else {
    output = originalOutput;
    validationStatus = 'read_only';
}

return [{
    json: {
        output,
        validation_status: validationStatus,
        verified_draft_ids: verifiedDrafts.map(
            draft => draft.draft_id
        ),
        tools_called: steps.map(
            step => step.action?.tool
        ).filter(Boolean),
        draft_tool_calls: draftSteps.length
    }
}];