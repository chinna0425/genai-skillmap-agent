import os
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from langchain.tools import tool
import requests
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

GOOGLE_API_KEY=os.getenv("GOOGLE_API_KEY")
tavily_api_key=os.getenv("TAVILY_API_KEY")
rapid_api_key=os.getenv('RAPID_API_KEY')

checkpointer=InMemorySaver()
config={
    "configurable":{"thread_id":"1"}
}

model=init_chat_model(
    model="gemini-3.5-flash",
    model_provider="google_genai",
    api_key=GOOGLE_API_KEY
)

skill_demand_tool =TavilySearch(
    max_results=5,
    topic="general",
    search_depth="advanced",
    tavily_api_key=tavily_api_key,
)

# Step 3: Create Custom Job Search Tool
@tool
def search_jobs(skills:str,location:str)->list[dict]:
  """Search for jobs requiring a specific skill using JSearch API from RapidAPI."""
  print(f"\nCalling search_jobs tool")
  print(f"Searching jobs for: {skills} in {location}")

 
  url="https://jsearch.p.rapidapi.com/search-v2"
  querystring={
      "query": f"{skills} jobs in {location}",
      "num_pages": "1",
      "country": "in"
  }

  headers={
      "x-rapidapi-key":rapid_api_key,
      "x-rapidapi-host":"jsearch.p.rapidapi.com"
  }

  response=requests.get(url,headers=headers,params=querystring)
  data=response.json()

  jobs=data.get("data").get("jobs")
  
  result=[]
  for job in jobs:
    result.append({
        "title":job.get("job_title",""),
        "company":job.get("employer_name",""),
        "location":job.get("job_city",""),
        "employment_type":job.get("job_employment_type",""),
        "description":job.get("job_description","")[:100]+"...",
        "apply_link":job.get("job_apply_link","")
    })

  return result


system_prompt=system_prompt = """
You are a Skill-to-Career Mapping assistant that helps students understand skill demand and find matching job opportunities.
You have access to these tools:
- skill_demand_tool: Search for industry demand, salary insights, and career trends
- search_jobs: Find actual job listings requiring specific skills
Help the student by researching the skill they ask about and finding relevant opportunities. Present results in a clean, readable format with clear sections and proper spacing. 
Include all job details with apply links. Don't use markdown format.
"""

agent=create_agent(
    model=model,
    tools=[skill_demand_tool,search_jobs],
    system_prompt=system_prompt,
    checkpointer=checkpointer,
    debug=True
)
user_query="What's the demand for generative ai in the industry and show me related job openings in India"
messages=[{"role":"user","content":user_query}]

response=agent.invoke({"messages":messages},config=config)
print(response["messages"][-1].content[0]["text"])

response1 = agent.invoke({
    "messages": [{"role": "user", "content":"Tell me more about the second job."}]
},config=config)

print(response["messages"][-1].content)
