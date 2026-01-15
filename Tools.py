from langchain.tools import tool
from langgraph.prebuilt import ToolNode
from serpapi import GoogleSearch   # or: from google_search_results import GoogleSearch
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, WikipediaQueryRun
import os
from dotenv import load_dotenv

load_dotenv()

os.environ['TAVILY_API_KEY'] = os.getenv('TAVILY_API_KEY')

# SerpAPI key
key = os.environ['SERPAPI_API_KEY'] = os.getenv('SERPAPI_API_KEY')




@tool("search_courses")
def search_courses(course: str, n: int = 5) -> str:
    """Search for online courses related to the given topic and return a clean formatted list."""
    params = {
        "engine": "google",
        "q": course,
        "hl": "en",
        "gl": "us",
        "device": "desktop",
        "api_key": key,
    }

    search = GoogleSearch(params)
    results = search.get_dict()

    organic_results = results.get("organic_results", [])

    if not organic_results:
        return f"No courses found for '{course}'. Try a different query."

    lines = [f"Top courses for: {course}\n"]

    # show only top n
    for i, item in enumerate(organic_results[:n], start=1):
        title = item.get("title", "No title")
        link = item.get("link", "No link")
        snippet = item.get("snippet", "")

        lines.append(
            f"{i}. {title}\n"
            f"   Link   : {link}\n"
            f"   Summary: {snippet}\n"
        )

    return "\n".join(lines)


@tool("search_places")
def search_places_tool(query: str) -> str:
    """Search for nearby places such as restaurants, coffee shops, gyms, etc."""
    
    params = {
        "engine": "google",
        "q": query,
        "hl": "en",
        "gl": "us",
        "api_key": key,
    }

    search = GoogleSearch(params)
    results = search.get_dict()

    # Try all possible keys where place data may exist
    raw_places = (
        results.get("local_results")
        or results.get("discover_more_places")
        or results.get("place_results")
        or []
    )

    # Normalize to list
    if isinstance(raw_places, dict):
        places = raw_places.get("places", [])  # Some SerpAPI formats use this
    elif isinstance(raw_places, list):
        places = raw_places
    else:
        return f"Error: Unexpected data format -> {type(raw_places)}"

    if not places:
        return f"No places found for '{query}'."

    # Build clean output
    formatted = [f"\n📍 Best matches for: **{query}**\n"]

    for i, place in enumerate(places[:5], start=1):
        formatted.append(
            f"{i}. {place.get('title', 'Unknown')}\n"
            f"   ⭐ Rating: {place.get('rating', 'N/A')}\n"
            f"   📍 Address: {place.get('address', 'No address available')}\n"
        )

    return "\n".join(formatted)


@tool("search_jobs")
def search_jobs(query: str, location: str, max_results: int = 5) -> str:
    """Search for jobs using SerpAPI and return formatted results."""
    
    params = {
        "engine": "google_jobs",
        "q": query,
        "location": location,
        "api_key": key
    }

    search = GoogleSearch(params)
    results = search.get_dict()

    jobs = results.get("jobs_results", [])

    if not jobs:
        return f"No jobs found for '{query}' in '{location}'."

    output = [f"\n💼 Jobs for: **{query}** in **{location}**\n"]

    for i, job in enumerate(jobs[:max_results], start=1):
        title = job.get("title", "Unknown")
        company = job.get("company_name", "Unknown company")
        place = job.get("location", "Unknown location")
        via = job.get("via", "").strip()
        posted = job.get("detected_extensions", {}).get("posted_at", "N/A")

        output.append(
            f"{i}. {title}\n"
            f"   🏢 {company}  |  📍 {place}\n"
            f"   📅 Posted: {posted}\n"
            f"   🔗 Source: {via}\n"
        )

    return "\n".join(output)

@tool("draft_email")
def draft_email(purpose: str, details: str) -> str:
    """Draft a professional email. Purpose examples: 'follow-up after interview', 'ask professor for project', 'apply for internship'."""
    return f"purpose={purpose}\ndetails={details}"


@tool("search_flights")
def search_flights(departure: str, arrival: str, date_out: str, date_return: str = "", currency: str = "INR") -> str:
    """Search for flights using SerpAPI Google Flights engine.
    
    Args:
        departure (str): Airport code or city (example: "DEL", "New York")
        arrival (str): Airport code or city (example: "SFO", "London")
        date_out (str): Outbound date format YYYY-MM-DD
        date_return (str): Optional return date format YYYY-MM-DD
        currency (str): Currency format (USD/INR/EUR)
    """

    params = {
        "engine": "google_flights",
        "departure_id": departure,
        "arrival_id": arrival,
        "outbound_date": date_out,
        "currency": currency,
        "hl": "en",
        "api_key": key
    }

    if date_return:
        params["return_date"] = date_return

    search = GoogleSearch(params)
    results = search.get_dict()

    flights = results.get("best_flights", []) or results.get("other_flights", [])

    if not flights:
        return f"No flights found from {departure} → {arrival} on {date_out}."

    formatted = [f"✈️ Flight results: {departure} → {arrival} ({currency})\n"]

    for i, flight in enumerate(flights[:5], start=1):
        price = flight.get("price", "N/A")
        flight_details = flight.get("flight", [{}])[0]
        airline = flight_details.get("airline", "Unknown")
        duration = flight_details.get("duration", "Unknown")
        stops = "Non-stop" if flight_details.get("stops") == 0 else f"{flight_details.get('stops')} stops"

        formatted.append(
            f"{i}. {airline}\n"
            f"   💵 Price: {price}\n"
            f"   ⏱ Duration: {duration}\n"
            f"   🚏 Stops: {stops}\n"
        )

    return "\n".join(formatted)

tasks = []

@tool("add_task")
def add_task(task: str) -> str:
    """Add a task related to study, job search, or applications."""
    tasks.append(task)
    return f"Task added: {task}"

@tool("list_tasks")
def list_tasks(_: str = "") -> str:
    """List all current tasks."""
    if not tasks:
        return "No tasks yet."
    return "Your tasks:\n" + "\n".join(f"- {t}" for t in tasks)

@tool("arxiv_wrapper")
def arxiv_wrapper(paper:str):
    """Arxiv API Wrapper"""
    arxiv_wrapper = ArxivAPIWrapper(top_k_results=2, doc_content_chars_max=1500)
    arxiv = ArxivQueryRun(api_wrapper=arxiv_wrapper, description="Query arxiv paper")
    return arxiv.run(paper)

@tool("wiki")
def wiki(query: str) -> str:
    """Wikipedia API Wrapper"""
    wikipedia_wrapper = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1500)
    wiki = WikipediaQueryRun(api_wrapper=wikipedia_wrapper)
    return wiki.run(query)

@tool("search_shopping")
def search_shopping_tool(query: str, location: str = "India", max_results: int = 5) -> str:
    """
    Search Google Shopping in India for a product and return formatted results.

    Args:
        query: Product name (example: 'iPhone 15', 'laptop', 'AirPods', etc.)
        location: Default set to India but can be changed.
        max_results: Number of results to display.
    """

    params = {
        "engine": "google_shopping",
        "q": query,
        "location": location,
        "google_domain": "google.co.in",  # 🇮🇳 Indian Market
        "hl": "en",
        "gl": "in",                      # 🇮🇳 Indian Region
        "api_key": key
    }

    try:
        search = GoogleSearch(params)
        results = search.get_dict()
        items = results.get("shopping_results", [])
    except Exception as e:
        return f"⚠️ Error accessing Google Shopping: {e}"

    if not items:
        return f"❌ No shopping results found for '{query}' in India."

    formatted = [f"\n🛍️ Top shopping results for **{query}** in India 🇮🇳\n"]

    for i, item in enumerate(items[:max_results], start=1):
        title = item.get("title", "Unknown Product")
        price = item.get("price", "N/A")
        seller = item.get("source", "Unknown Seller")
        link = item.get("link", "No link available")

        formatted.append(
            f"{i}. {title}\n"
            f"   💵 Price: {price}\n"
            f"   🛒 Seller: {seller}\n"
            f"   🔗 Buy: {link}\n"
        )

    return "\n".join(formatted)

@tool("duck_search")
def duckduckgo_search(query: str, max_results: int = 5) -> str:
    """
    Search the web using DuckDuckGo (via SerpAPI) and return results cleanly.
    """

    params = {
        "engine": "duckduckgo",
        "q": query,
        "kl": "en-in",   # for India results (you can change to "us-en")
        "api_key": key,
    }

    try:
        search = GoogleSearch(params)
        results = search.get_dict()
    except Exception as e:
        return f"⚠️ Error querying DuckDuckGo: {e}"

    organic_results = results.get("results", results.get("organic_results", []))

    if not organic_results:
        return f"❌ No search results found for '{query}'."

    response = [f"\n🔍 DuckDuckGo Search Results for **{query}**:\n"]

    for i, item in enumerate(organic_results[:max_results], start=1):
        title = item.get("title", "No Title")
        link = item.get("link", "No Link")
        snippet = item.get("snippet", "")

        response.append(f"{i}. {title}\n   🔗 {link}\n   📝 {snippet}\n")

    return "\n".join(response)

tavily=TavilySearchResults()
# List of all tools
tools = [tavily,search_courses, search_places_tool, search_jobs, wiki, arxiv_wrapper,duckduckgo_search,draft_email,add_task,list_tasks,search_shopping_tool]

# LangGraph ToolNode
tool_node = ToolNode(tools)



