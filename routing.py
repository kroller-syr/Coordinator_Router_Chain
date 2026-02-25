from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableBranch
from dotenv import load_dotenv
load_dotenv()


llm = ChatOpenAI(model="gpt-4.1-mini", temperature=0)

#Define simulated sub-agent handlers for demonstration
def booking_handler(request: str) -> str:
    """Simulates the booking agent handling a request."""
    print("\n---Delegating to Booking Agent---")
    return f"Booking Handler Processed Request: '{request}' . Result: Simulated Booking Action"

def info_handler(request: str) -> str:
    """Simulates the information retrieval agent handling a request."""
    print("\n---Delegating to Information Retrieval Agent---")
    return f"Info Handler Processed Request: '{request}' . Result: Simulated Information Retrieval"

def unclear_handler(request: str) -> str:
    """Handles requests that are unclear or do not fit other categories."""
    print("\n---Delegating to Unclear Handler---")
    return f"Unclear Handler Processed Request: '{request}' . Result: Simulated Clarification Needed"

#Define Coordinator Router Chain
#This chain decides which handler to delegate to. 
coordinator_router_prompt = ChatPromptTemplate.from_messages([
    ("system", """Analyze the user's request and determine which specialist 
     handler should process it. 
     -If the request is related to booking (e.g., "Book a flight", "Reserve a hotel"), route to the Booking Handler.
     -For all other general information questions, output 'info'.
     -If the request is unclear or doesn't fit the above categories output 'unclear'.
     ONLY output one word: 'booker', 'info', or 'unclear'. """),
     ("user", "{request}")
])

if llm:
    coordinator_router_chain = coordinator_router_prompt | llm | StrOutputParser()

#Define the delegation Logic
#Use runnable branches to rpute based on the router chains output
branches = {
    "booker" : RunnablePassthrough.assign(output=lambda x: booking_handler(x["request"]['request'])),
    "info" : RunnablePassthrough.assign(output=lambda x: info_handler(x["request"]['request'])),
    "unclear" : RunnablePassthrough.assign(output=lambda x: unclear_handler(x["request"]['request']))
}

#Create the RunnableBranch. It takes the output of the router chain
# and routes the original input ('request') to the corresponding handler.
delegation_branch = RunnableBranch(
    (lambda x: x['decision'].strip() == 'booker', branches['booker']),
    #Added Strip()
    (lambda x: x['decision'].strip() == 'info', branches['info']),
    #Added Strip()
    branches["unclear"] #Default branch for 'unclear' or any unexpected output
)

#Combine the router chain and the delegation branch into a single runnable
#The router chains output ('decision') is passed along with the orgiginal input ('request') to the delegation branch.
coordinator_agent = {
    "decision" : coordinator_router_chain,
    "request" : RunnablePassthrough()
    } | delegation_branch | (lambda x: x['output']) #Extract the final output from the branch   


#Example usage 
def main():
    if not llm:
        print("LLM is not available. Please check your configuration.")
        return
    print("---Running a Booking Request---")
    request_a = "Book me a flight to Berlin."
    result_a = coordinator_agent.invoke({"request": request_a})
    print(f"Final Result: {result_a}")

    print("\n---Running an Information Request---")
    request_b = "What is the capital of France?"
    result_b = coordinator_agent.invoke({"request": request_b}) 
    print(f"Final Result: {result_b}")

    print("\n---Running an Unclear Request---")
    request_c = "I want to do something fun."
    result_c = coordinator_agent.invoke({"request": request_c})
    print(f"Final Result: {result_c}")

if __name__ == "__main__":    main()

