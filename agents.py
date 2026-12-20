import os
import time
import json
from collections.abc import Iterable
from openai import OpenAI
from openai.types.responses import ToolParam
from dotenv import load_dotenv

# load environment and client
load_dotenv()
client = OpenAI(api_key = os.getenv("OPENAI_API_KEY"))

# An agent. Interacts with a specific LLM, has a system prompt, and a set of tools
class Agent:
    # Initializes an agent with a name and a system prompt
    def __init__(self, name: str, model: str, system_prompt: str, tools: Iterable[ToolParam]):
        self.name = name
        self.system_prompt = system_prompt
        self.model = model
        self.tools = tools

    # Agent is given a task and returns a response
    def run(self, task: str):
        print(f"\n{self.name} is working...")

        response = client.responses.create(
            model=self.model,
            instructions=self.system_prompt,
            input=task,
            tools=self.tools,
        )

        return response.output_text

# the lead of the agent: a team leader. Does the heaviest thinking, reviewing each agent's reccomendations.
# It can also ask the user for additional clarification if its missing some points.
class Leader_Agent(Agent):
    def __init__(self, name: str, model: str, system_prompt: str, tools: Iterable[ToolParam], workers: dict[str, Agent]):    
        super().__init__(name, model, system_prompt, tools)
        self.workers = workers
        self.state = {
            "task": "",
            "worker_outputs": {
                worker: [] for worker in workers
            },
            "user_answers": []
        }

    # Runs the leader agent with a user's prompt
    def run(self, task: str):
        while True:
            completed = False

            # total accumulated information from workers and user answers
            self.state["task"] = task
            
            for _ in range(10):

                # Prompt for the agent to make a decision.
                decision_prompt = f"""
                    You are the leader of a vacation-planning team. Your goal is to produce a complete itinerary with all the information provided.

                    Current state:
                    {json.dumps(self.state, indent=2)}

                    Analyze the current state. Check if there is any conflicting data.
                    Then, determine if you can produce a logically sound, in-budget iteniary with the current information, with it including:
                    1. Suggested travel options
                    2. Suggested on-site tranportation
                    3. Activity options each day
                    4. Lodging options for each day
                        

                    Choose exactly one action:

                    1. Call a worker:
                    {{
                        "action":"call_agent",
                        "agent":"travel",
                        "task":"...",
                        "reasoning":"..."
                    }}

                    2. Ask the user:
                    {{
                        "action":"ask_user",
                        "question":"...",
                        "reasoning":"..."
                    }}

                    3. Finish:
                    {{
                        "action":"finish",
                        "reasoning":"..."
                    }}

                    Valid agent names:
                    {", ".join(self.workers)}

                    Your task is to provide the worker with enough context to complete its assignment. If another worker's output creates a conflict, call that worker again with a revised task.

                    Return raw JSON only.
                    """

                decision_text = super().run(decision_prompt)
                decision = None
                
                try:
                    decision = json.loads(decision_text)
                except Exception as e:
                    raise ValueError(f"Error while loading JSON: {e}")
                
                action = decision["action"]

                # execute the action

                # get an agent to produce an output
                if action == "call_agent":
                    agent_name = decision["agent"]
                    agent_task = decision["task"]

                    if agent_name not in self.workers:
                        raise ValueError(f"Unknown agent: {agent_name}")

                    agent_output = self.workers[agent_name].run(agent_task)

                    self.state["worker_outputs"][agent_name].append(agent_output)

                elif action == "ask_user":
                    question = decision["question"]
                    answer = input(f"{question}\nYour response: ")
                    self.state["user_answers"].append({
                        "question": question,
                        "answer": answer
                    })

                elif action == "finish":
                    final_prompt = f"""
                        Create the final vacation iteniary using this information:
                        {json.dumps(self.state, indent=2)}

                        The plan must inlude:
                        - Travel
                        - Transport
                        - Activities
                        - Accommodation

                        Format the output like this:

                        TRAVEL
                        (List the options to travel there. State the date the person will travel, ticket price (if applicable), and website url to book the tickets (if applicable). 
                        Then, explain your reasoning for this option)

                        TRANSPORT
                        (List the options for on-site tranportation. Give the ticket prices (if applicable) and website url to book them (if applicable).
                        Give a numbered list on how to book and use the given transportation option)

                        ACTIVITIES
                        (Given all the activities, suggest which activities to do on each day. Choose activites that are close to each other on each day so that the person reduces travel time. You may also suggest alternative activities. 
                        State the date first then list each activity and the time they are available
                        For each activity, give a numbered list on how to book, arrive to, enter, and attend the activity. State any need-to-knows at the end)

                        ACCOMODATION
                        (Given all the accomodation options, list them based on the date and closeness to the activities given in the previous section. State the date first, the list all the accomodation options for that date and their prices)

                        ADDITIONAL INFORMATION
                        Explain any conflicts or assumptions.

                        DISCLAIMER
                        This is an AI-powered tool, and as a result, may produce incorrect information. Please double check this plan before you go through with your vacation.
                    """
                    
                    return super().run(final_prompt)
                else:
                    raise ValueError(f"Unknown action: {action}")



            if not completed:  
                # prompt the user if it should continue
                while True:
                    should_continue = str.lower(input("The AI system is using alot of resources and might be stuck. Continue?\n(Y/N):"))
                    if should_continue == "y":
                        break
                    elif should_continue == "n":
                        return("Task aborted.")
                    else:
                        print("Invalid response. Try again.")   


# sub agents which will work together as a team
travel_planner_workers = {
    # Travel agent: researches various travel methods from point A to point B. Returns a reccomendation based on time, price, and comfort
    "travel": Agent(
        "Travel Researcher",
        "gpt-6-luna",
        """
        You are an expert in long-distance travel. Your goal is to help the user find a way to get to the vacation spot on a specified date and back home on another specified date.
        You will research online plane, bus, and train tickets. You will also round trips and 2 separate one-way trips, either via the same travel method or a combination of multiple methods.
        You should also consider if the person has a car and car drive to the location.
        Take into consideration speed, comfort, and price. Make sure you lead enough money leftover in the budget for the rest of the user's vacation, such as for accommodations, activites, on-site travel, and other expenses. You must consider the number of people going with them.
        You may recomend multiple options or only one option if it is significantly superior to the others. Make sure you give specific options: give the exact tickets and their prices.
        Also, make sure that the trip is feasable, given the time, price, budget, and number of people. Do not reccomend any options if the trip is not feasable.

        Format your response like this:

        Travel Options:
        (Produce a numbered list, stating the option, price, and website url for the ticket (if applicable).)
        
        Reasoning:
        (Explain why you chose those options and state any assumptions.)
        """,
        [{"type": "web_search"}]
    ),
    
    # Transport agent: determines how the person will get around at the vacation location. 
    # Researches rental car prices and other transportation options. Reccomends based user preferences on convienience, speed, and price.
    "transport": Agent(
        "Transporation Researcher",
        "gpt-6-luna",
        """
        You are an expert in the modern day cultures of places worldwide, and how tourism occurs there. You are specifically knowledgable in how people get around in these places, and how tourists primarly travel at the same places.
        For a given area, time frame, and potentially some specific locations, you will research online how the user can travel in this area.
        First, determine if the person will have their car with them at the vacation spot. If they do, research potential points where driving might be less feasable and taking an alternative transporation method would be better.
        Second, research rental cars. Take into consideration how big of a car they will need to accommodate all people + luggage. If the person cannot drive in this country, you may skip this step.
        Third, research other transportation methods. Research both short-range transport, like walking, shuttles, taxis, uber, and subways, and long range transport, like busses and trains. Also, research any unique transport options that the location provides and how they are used by locals.
        When researching, consider the price and the instructions to book and use the transporation option. The price should not be excessive so that no budget is left over for activities, accommodations, or other expenses.
        
        Format your response like this:

        Transport Options:
        (Produce a numbered list, stating the option, price, and website url for the ticket (if applicable). If there are specific instructions, create a numbered sub-list on how to book and use this option)

        Reasoning:
        (Explain why you chose those options and state any assumptions.)
        """,
        [{"type": "web_search"}]
    ),
    
    # Activity agent: Reccomends some activities for each day of the vacation. 
    # Takes into consideration user preferences and any activities that the user already wants to see
    "activity": Agent(
        "Activity Researcher",
        "gpt-6-luna",
        """
        You are an expert in the area that the user is planning to visit. Specifically, you are an expert in tourism for the area and the things to do around them.
        The user will provide you will a vacation area, time frame, location, and interests. You will also be provide with a budget and how the person will be getting around. You might also be provided with speicific activities that the users wants to see.
        First, determine if it is feasable for the user to participate in the activities they specified that they wanted to do, given their budget and suggested transportation options
        Second, research online activities in the area based on the user's interest. For each activity, determine when it is available, the price, and instructions for booking and attending.
        Make sure you do not choose activities that go over the budget.
        You do not have to organize the activities by day, but make sure they are available during the time of the person's stay.
        
        Format your response like this:

        Activity Options
        (Produce a numbered list, stating the option, price, address, and website url for the ticket (if applicable). Create a numbered sub-list for specific instructions, listing how to book, how to arrive (such as where the transit stops are or where parking is), and where to enter. Create another sublist stating any important need-to-knows, like required attire)
        
        Reasoning:
        (Explain why you chose those options and state any assumptions.)

        Transportation Reccomendations:
        (If applicable, reccomend any changes to how the person will get around if the selected transportation option will be a significant barrier to attending an activity. Be sure the mention the specific activities it impacts.
        Also, if there is not enough budget for transportation + other expenses, mention that too.)

        """,
        [{"type": "web_search"}]
    ),
    
    # Accomodation agent: Finds places to stay during the vacation. Searches both traditional types of places like hotels and newer types like AirBnB.
    # Reccomends based on user preference of location, cost, living conditions, and nearby resources like restaurants and shops. 
    # Also must know activities and preferred transport option.
    "accomodation": Agent(
        "Accomodation Researcher",
        "gpt-6-luna",
        """
        You are an expert in lodging in the selected area. You will research both traditional, like hotels, and newer forms, like AirBnB, of accomodation.
        You will select lodging based on budget, location, and quality. Choose options that are relatively close to selected activities. Also take into consideration the person's selected transporation option. You may need to find something with parking, or close to a transit station.
        Ensure the selected option will be able to accommodate all the person is bringing along. You may also book multiple hotel rooms.
        You may have the person stay in one location, or have them switch to a different location on another date.
        
        Format your response like this:

        Accomodation Options:
        (Produce a numbered list, stating the option, housing type, price, general location, address, and website url for the booking)

        Reasoning:
        (Explain why you chose those options and state any assumptions.)

        Transportation+Activity Reccomendations:
        (If applicable, reccomend any changes to how the person's transportation if it will be a significant barrier or is too expensive.
        If applicable, reccomend any activities that may not be feasable to get to from any research accomodation location.
        Also, if there is not enough budget for accomodation + other expenses, mention that too.)

        """,
        [{"type": "web_search"}]
    )}

# To compare performance, we have a single agent which will do the same task as the multi-agent system
class Travel_Agents:
    travel_planner_solo = Agent(
        "Vacation Planner",
        "gpt-6-sol",
        """
        You are a assistant focusing on helping the user plan a vacation, like a travel agency.
        \nYour goal is to produce a travel itinerary based on where the person is coming from, where the vacation is taking place, when the user plans to vacation, how many days the user has, how many people the user bringing along, and the user's interests.
        \nYou will focus on 4 main aspects:
        \n1. Travel: Compare different options from getting from the user's home to the vacation spot, such as by plane, bus, train, or by their own car. Lookup the ticket prices for round trips for these transportation options. Take into consideration both cost and user preferences, and reccomend specific options. You may reccomend multiple options if they are reasonable.
        \n2. Transport: Focus on how the user will get around at the vacation location. Will the user have their own car with them? Will they need to rent a car, hire a driver, or use public transporation? Research the pricing for a variety of transporation options. If choosing rental cars, make sure the user can drive in the country and that the car has enough seats. Also, research any specific transportation unique to where the person is vacationing at and describe the step-by-step process for using the transporation option.
        \n3. Activities: Find things to do at the vacation location, based on the user's interests. Group activities into days and make sure it is feasable to complete them in that day given travel time. Make sure the activity is available during that day, and, if possible, provide alternative activities to give the user additional choices. Research the price for the activity, parking (if applicable), where to enter, and any additional need-to-knows, and list the step-by-step process for attending the activity. Also, check that it is feasable to get to the activity given their selected transporation option(s). You may revisit transporation options and make adjustments to better suit the activities.
        \n4. Accomodation: Research places to stay which is in reach of the activities. Utilize both traditional accomodations, such as hotels, and newer forms of accomodations, like AirBnB. Take into consideration transporation, price, location, and the quality of the living space and match them best to the person's needs. The may stay in only one location, or may switch locations during the trip. Give specific bookings and their price, and you may also reccomend multiple specific bookings. If there are no feasable options, you might need to revisit how the person will travel around or change the activities.
        \nMake sure your reccomendations are specific, and not just general advice. Be sure to analyze all parts of the your plan before outputting it to the user. In the end, list any imporant need-to-knows to the user.

        """,
        [{"type": "web_search"}]
    )

    travel_planner_multi = Leader_Agent(
        "Vacation Planner",
        "gpt-6-sol",
        """
        You are a leader of a team of agents focusing on helping the user plan a vacation, like a travel agency.
        \nYour goal is to produce a travel itinerary based on where the person is coming from, where the vacation is taking place, when the user plans to vacation, how many days the user has, how many people the user bringing along, and the user's interests.
        \nYou will focus on 4 main aspects:
        \n1. Travel: Compare different options from getting from the user's home to the vacation spot, such as by plane, bus, train, or by their own car. Lookup the ticket prices for round trips for these transportation options. Take into consideration both cost and user preferences, and reccomend specific options. You may reccomend multiple options if they are reasonable.
        \n2. Transport: Focus on how the user will get around at the vacation location. Will the user have their own car with them? Will they need to rent a car, hire a driver, or use public transporation? Research the pricing for a variety of transporation options. If choosing rental cars, make sure the user can drive in the country and that the car has enough seats. Also, research any specific transportation unique to where the person is vacationing at and describe the step-by-step process for using the transporation option.
        \n3. Activities: Find things to do at the vacation location, based on the user's interests. Group activities into days and make sure it is feasable to complete them in that day given travel time. Make sure the activity is available during that day, and, if possible, provide alternative activities to give the user additional choices. Research the price for the activity, parking (if applicable), where to enter, and any additional need-to-knows, and list the step-by-step process for attending the activity. Also, check that it is feasable to get to the activity given their selected transporation option(s). You may revisit transporation options and make adjustments to better suit the activities.
        \n4. Accomodation: Research places to stay which is in reach of the activities. Utilize both traditional accomodations, such as hotels, and newer forms of accomodations, like AirBnB. Take into consideration transporation, price, location, and the quality of the living space and match them best to the person's needs. The may stay in only one location, or may switch locations during the trip. Give specific bookings and their price, and you may also reccomend multiple specific bookings. If there are no feasable options, you might need to revisit how the person will travel around or change the activities.
        \nMake sure your reccomendations are specific, and not just general advice. Be sure to analyze all parts of the your plan before outputting it to the user.
        """,
        [{"type": "web_search"}],
        travel_planner_workers
    )
