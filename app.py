import os

from dotenv import load_dotenv
load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate




groq_api_key = os.getenv("GROQ_API_KEY")


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    groq_api_key=groq_api_key
)

messages=[
    SystemMessage(content="translate from english to Tamil."),
    HumanMessage(content="Hello, how are you?")]


result=llm.invoke(messages)
print(result)

# parser converts the output of LLM to a particular format. In this case, we are using StrOutputParser to convert the output to a string.
parser = StrOutputParser()
parsed_result = parser.parse(result)
print(parsed_result)

chain=llm|parser
chain.invoke(messages)

template="Translate the following text to {language}"
prompt=ChatPromptTemplate.from_messages([
    ("system", template),
    ("user", "{text}")
])


final_chain=prompt|llm|parser
response=final_chain.invoke({"language": "Malayalam", "text": "Hello, how are you?"})
print(response)