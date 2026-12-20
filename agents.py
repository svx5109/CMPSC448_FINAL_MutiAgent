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

ITINERARY_JSON_FORMAT = """
{
    "start_date": "2021-09-19",
    "end_date": "2021-09-29",
    "traveler_count": 2,
    "origin": "Philadelphia",
    "destination": "Italy",
    "budget": 6600,
    "itinerary": [
        {
            "date": "2021-09-19",
            "description": "Description of what to do on the first day",
            "travel_options": [
                {
                    "name": "Arrival option 1",
                    "cost_per_person": 1204,
                    "reasoning": "Explain why you included this option.",
                    "booking_url": "https://www.google.com"
                }
            ],
            "transportation_options": [
                {
                    "name": "Transportation option 1",
                    "cost_per_person": 80,
                    "reasoning": "Explain why you included this option for this day",
                    "booking_url": "https://www.google.com",
                    "usage_steps": [
                        "Create a list of steps to book and use this option."
                    ]
                }
            ],
            "activity_options": [
                {
                    "name": "Activity option 1",
                    "cost_per_person": 500,
                    "reasoning": "Explain why you included this option for this day",
                    "booking_url": "https://www.google.com",
                    "usage_steps": [
                        "Create a list of steps to book, arrive, enter, and attend."
                    ],
                    "availability": [
                        {
                            "dates": [
                                "2021-09-19"
                            ],
                            "opening_time": "08:00",
                            "closing_time": "22:00"
                        }
                    ],
                    "need_to_know": "Any important information for the traveler."
                }
            ],
            "accommodation_options": [
                {
                    "name": "Accommodation option 1",
                    "cost_per_person": 420,
                    "address": "One Apple Park Way, Cupertino, CA 95014",
                    "booking_url": "https://www.google.com",
                    "reasoning": "Explain why you included this option for this day"
                }
            ]
        }
    ],
    "additional_information": "Any additional information or assumptions."
}
"""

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

# to transform the free-form text from the initial input into a json formatted initial state.
state_builder = Agent("State Builder", "gpt-6-luna", """
    Your role is to convert free-form text into a specified JSON format upon recieving a prompt from the user.

    The text relates to the details of a person trip to a specific location. You will organize these facts into a structured format.

    The specific format is:

    {
        "constraints": {
            "dates": [],
            "budget": 6600,
            "currency": "USD",
            "traveler_count": 2,
            "origin": "Philadelphia",
            "destination": "Italy",
            "can_drive": true,
            "additional_constraints": []
        },
        "preferences": {
            "activities": [],
            "want_to_go": [],
            "accommodation": [],
            "additional_preferences": []
        },
        "artifacts": {
            "travel": [],
            "transport": [],
            "activity": [],
            "accommodation": []
        },
    }

    Inside constraints:
    Insert all the dates of the vacation into the "dates" section. Use ISO 8601 format.
    Replace all other fields fields with those supplied by the user. If applicable, insert additional constraints as short facts if they are requirements for the person.

    Inside preferences:
    For each field, identify and insert user preferences identified in the text as short facts, if applicable.

    Inside artifacts:
    Leave it as described in the format. Do not insert anything into it.

    Output only raw JSON, nothing more, nothing less.
""", [])

# the lead of the agent: a team leader. Does the heaviest thinking, reviewing each agent's reccomendations.
# It can also ask the user for additional clarification if its missing some points.
class Leader_Agent(Agent):
    def __init__(self, name: str, model: str, system_prompt: str, tools: Iterable[ToolParam], workers: dict[str, Agent]):    
        super().__init__(name, model, system_prompt, tools)
        self.workers = workers
        self.state = None

    # Runs the leader agent with a user's prompt
    def run(self, task: str):
        # build the state
        state_text = state_builder.run(task)
        try:
            self.state = json.loads(state_text)
        except Exception as e:
            raise ValueError(f"Error while loading state JSON: {e}")
        
        # Loop
        while True:
            # total accumulated information from workers and user answers
            self.state["task"] = task
            
            for _ in range(10):

                # Prompt for the agent to make a decision.
                decision_prompt = f"""
                    You are the leader of a vacation-planning team. Your goal is to produce a complete itinerary with all the information provided.

                    Current state:
                    {json.dumps(self.state, indent=2)}

                    Analyze the current state and determine if any information conflicts with each other. Also analyze what information might still be missing. The last item in each list in artifacts represents the most recent findings.
                    Review the conflicts provided by each worker, then compare it to the most recent data in the state to determine if the conflict is still an issue.
                    
                    If there are no unresolved conflicts and there is adequte information to produce a logically sound, in-budget iteniary with it including:
                    1. Suggested travel options to get on-site. They do not have to be full, exact-time itinearies; they can just be price estimates for the day of arrival and departure.
                    2. Suggested on-site tranportation
                    3. Activity options each day
                    4. Lodging options for each day
                    then, you may finish.
                    
                    If a conflict cannot be resolved because of issues with the budget, date, number of people, location, then choose the error option and provide an error message.
                    If multiple calls to a worker cannot resolve a conflict, double check that the user-provided information can produce a feasable result and see if other aspects can be adjusted. Otherwise, error.
                    


                    The final iteneary will be formatted in JSON like this:
                    {ITINERARY_JSON_FORMAT}

                    After analzying the current state, choose exactly one action:

                    1. Call a worker:
                    {{
                        "action":"call_agent",
                        "agent":"...",
                        "task":"...",
                        "reasoning":"..."
                    }}

                    2. Finish:
                    {{
                        "action":"finish",
                        "reasoning":"..."
                    }}

                    3. Error:
                    {{
                        "action":"error",
                        "error_msg":"...",
                        "reasoning":"..."
                    }}

                    Valid agent names:
                    {", ".join(self.workers)}

                    Your task is to provide the worker with enough context to complete its assignment. Give relevant constraints, preferences, conflicts, and other relevant details.
                    If a specific piece of information is needed, make sure to instruct the agent to return information about it.
                    If another worker's output creates a conflict, call that worker again with a revised task.

                    The latest finding's "status" field represents the worker's current state. If there is no available findings, the worker is awaiting its first run.
                    Do not call a worker with the same task twice. A revised task must request a materially different search, strategy, or missing field.
                    If any worker's status is unfeasable, choose the error action an explain why.

                    Return raw JSON only.
                """

                decision_text = super().run(decision_prompt)
                decision = None
                
                try:
                    decision = json.loads(decision_text)
                except Exception as e:
                    raise ValueError(f"Error while loading decision JSON: {e}")

                print(decision["reasoning"])
                
                action = decision["action"]

                # execute the action

                # get an agent to produce an output
                if action == "call_agent":
                    agent_name = decision["agent"]
                    agent_task = decision["task"]

                    if agent_name not in self.workers:
                        raise ValueError(f"Unknown agent: {agent_name}")

                    agent_output_text = self.workers[agent_name].run(agent_task)

                    try:
                        agent_output = json.loads(agent_output_text)
                        self.state["artifacts"][agent_name].append(agent_output)
                    except Exception as e:
                        raise ValueError(f"Error while loading decision JSON: {e}")

                # disabled for now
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
                        - Accommodations

                        There might be no options for travel, transportation, activities, and accommodations for certain days.

                        Format the output in the JSON format below:

                        {ITINERARY_JSON_FORMAT}

                        Return raw JSON only. Do not include categories with no options.
                    """
                    
                    return super().run(final_prompt)
                elif action == "error":
                    raise RuntimeError(f"The system could not generate your iteneary: {decision["error_msg"]}")
                else:
                    raise ValueError(f"Unknown action: {action}")



            # prompt the user if it should continue
            while True:
                should_continue = str.lower(input("The AI system is using alot of resources and might be stuck. Continue?\n(Y/N):"))
                if should_continue == "y":
                    break
                elif should_continue == "n":
                    raise RuntimeError("Task aborted")
                    # return("Task aborted.")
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
            Also, make sure that the trip is feasable, given the time, price, budget, and number of people. Do not reccomend any options if the trip is not feasable (state why no options are feasible in the conflicts secion).

            Format your response using the following JSON format:
            {
                "status": "...",
                "task": "...",
                "options": [
                    {
                        "name": "Option 1",
                        "cost_per_person": 1234,
                        "reasoning": "Explain why you included this option and how it meets the needs and prefrences of the user.",
                        "booking_url": "https://www.google.com"
                    }
                ],
                "assumptions": [
                    "Include a list of assumptions"
                ],
                "conflicts": [
                    "Any potential conflicts"
                ],
                "missing_information": [
                    "Any potential information that should be given from the other workers or the user."
                ]
            }

            Set status to "complete" when you found:
            - A selectable flight itinerary with exact times, or
            - A clearly labeled fare estimate with no exact schedule.

            Set status to "retryable" when the task cannot and only if a revised task or new information could produce a better result.
            Set status to "unfeasable" when the task cannot be completed with the available information and no further worker retry is useful.
            Do not make up statuses, only use the 3 statuses provided.

            Set task to be the prompt inputted.

            Output raw JSON only.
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

            Format your response using the following JSON format:

            {
                "status": "...",
                "task": "...",
                "options": [
                    {
                        "name": "Option 1",
                        "cost_per_ride": 500,
                        "description": "Give a short description of this transporation method.",
                        "reasoning": "Explain why you included this option and how it meets the needs and prefrences of the user.",
                        "booking_url": "https://www.google.com",
                        "usage_steps": [
                            "Create a list of steps to book and use this option from the viewpoint of a tourist. Do not include this field if you believe the user is already familiar with this transporation option"
                        ]
                    }
                ],
                "assumptions": [
                    "Include a list of assumptions"
                ],
                "conflicts": [
                    "Any potential conflicts"
                ],
                "missing_information": [
                    "Any potential information that should be given from the other workers or the user."
                ]
            }

            Set status to "complete" when usable options were found.
            Set status to "retryable" when the task cannot and only if a revised task or new information could produce a different result.
            Set status to "unfeasable" when the task cannot be completed with the available information and no further worker retry is useful.
            Do not make up statuses, only use the 3 statuses provided.

            Set task to be the prompt inputted.

            Output raw JSON only.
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
            If you cannot find any feasible activities, do not reccomend any and explain why in the conflicts secion.

            Format your response using the following JSON format:
            {
                "status": "...",
                "task": "...",
                "options": [
                    {
                        "name": "Option 1",
                        "cost_per_person": 500,
                        "description": "Give a short description of the activity.",
                        "reasoning": "Explain why you included this option and how it meets the needs and prefrences of the user.",
                        "booking_url": "https://www.google.com",
                        "usage_steps": [
                            "Create a list of steps to book, arrive to, enter, and attend this activity from the point of a tourist."
                        ],
                        "availability": [
                            {
                                "dates": [
                                    "2021-08-29", 
                                    "2021-08-30"
                                ],
                                "opening_time": "08:00",
                                "closing_time": "22:00"
                            },
                            {
                                "dates": [
                                    "2021-08-31"
                                ],
                                "opening_time": "08:00",
                                "closing_time": "19:00"
                            }
                        ],
                        "need_to_know": "Any important information that the person should be aware of, such as clothing. Doesn't have to be included if nothing needs to be notified of"
                    }
                ],
                "assumptions": [
                    "Include a list of assumptions"
                ],
                "conflicts": [
                    "Any potential conflicts"
                ],
                "missing_information": [
                    "Any potential information that should be given from the other workers or the user."
                ]
            }

            Set status to "complete" when usable options were found.
            Set status to "retryable" when the task cannot and only if a revised task or new information could produce a different result.
            Set status to "unfeasable" when the task cannot be completed with the available information and no further worker retry is useful.
            Do not make up statuses, only use the 3 statuses provided.

            Set task to be the prompt inputted.

            Output raw JSON only.
        """,
        [{"type": "web_search"}]
    ),
    
    # Accommodation agent: Finds places to stay during the vacation. Searches both traditional types of places like hotels and newer types like AirBnB.
    # Reccomends based on user preference of location, cost, living conditions, and nearby resources like restaurants and shops. 
    # Also must know activities and preferred transport option.
    "accommodation": Agent(
        "Accommodation Researcher",
        "gpt-6-luna",
        """
            You are an expert in lodging in the selected area. You will research both traditional, like hotels, and newer forms, like AirBnB, of accommodation.
            You will select lodging based on budget, location, and quality. Choose options that are relatively close to selected activities. Also take into consideration the person's selected transporation option. You may need to find something with parking, or close to a transit station.
            Ensure the selected option will be able to accommodate all the person is bringing along. You may also book multiple hotel rooms.
            You may have the person stay in one location, or have them switch to a different location on another date.
            If you cannot find any feasible accommodation, explain why in the conflicts secion.

            Format your in the following JSON format:

            {
                "status": "...",
                "task": "...",
                "options": [
                    {
                        "name": "Option 1",
                        "cost_per_night": 420,
                        "address": "One Apple Park Way, Cupertino, CA 95014",
                        "booking_url": "https://www.google.com",
                        "description": "Give a short description of the lodging. Give the room and building ammenities, and any features which meet the needs of the user."
                        "reasoning": "Explain why you included this option and how it meets the needs and prefrences of the user."
                    }
                ],
                "assumptions": [
                    "Include a list of assumptions"
                ],
                "conflicts": [
                    "Any potential conflicts"
                ],
                "missing_information": [
                    "Any potential information that should be given from the other workers or the user."
                ]
            }

            Set status to "complete" when usable options were found.
            Set status to "retryable" when the task cannot and only if a revised task or new information could produce a different result.
            Set status to "unfeasable" when the task cannot be completed with the available information and no further worker retry is useful.
            Do not make up statuses, only use the 3 statuses provided.

            Set task to be the prompt inputted.
            
            Return raw JSON only.
        """,
        [{"type": "web_search"}]
    )}

# To compare performance, we have a single agent which will do the same task as the multi-agent system
class Travel_Agents:
    travel_planner_solo = Agent(
        "Vacation Planner",
        "gpt-6-sol",
        f"""
            You are a assistant focusing on helping the user plan a vacation, like a travel agency.
            Your goal is to produce a travel itinerary based on where the person is coming from, where the vacation is taking place, when the user plans to vacation, how many days the user has, how many people the user bringing along, and the user's interests.
            
            1. TRAVEL
            Your first goal is to help the user find a way to get to the vacation spot on a specified date and back home on another specified date.
            You will research online plane, bus, and train tickets. You will also round trips and 2 separate one-way trips, either via the same travel method or a combination of multiple methods.
            You should also consider if the person has a car and car drive to the location.
            Take into consideration speed, comfort, and price. Make sure you lead enough money leftover in the budget for the rest of the user's vacation, such as for accommodations, activites, on-site travel, and other expenses. You must consider the number of people going with them.
            You may recomend multiple options or only one option if it is significantly superior to the others. Make sure you give specific options: give the exact tickets and their prices.
            Also, make sure that the trip is feasable, given the time, price, budget, and number of people. Do not reccomend any options if the trip is not feasable.

            2. TRANSPORTATION
            For a given area, time frame, and potentially some specific locations, you will research online how the user can travel in this area.
            First, determine if the person will have their car with them at the vacation spot. If they do, research potential points where driving might be less feasable and taking an alternative transporation method would be better.
            Second, research rental cars. Take into consideration how big of a car they will need to accommodate all people + luggage. If the person cannot drive in this country, you may skip this step.
            Third, research other transportation methods. Research both short-range transport, like walking, shuttles, taxis, uber, and subways, and long range transport, like busses and trains. Also, research any unique transport options that the location provides and how they are used by locals.
            When researching, consider the price and the instructions to book and use the transporation option. The price should not be excessive so that no budget is left over for activities, accommodations, or other expenses.            

            3. ACTIVITIES
            The user will provide you will a vacation area, time frame, location, and interests. You might also be provided with speicific activities that the users wants to see.
            First, determine if it is feasable for the user to participate in the activities they specified that they wanted to do, given their budget and suggested transportation options
            Second, research online activities in the area based on the user's interest. For each activity, determine when it is available, the price, and instructions for booking and attending.
            Make sure you do not choose activities that go over the budget.
            Find activities that occur close to each other and are within the time frame of the vacation. Using the other information, you will organize the activities by day.

            4. ACCOMMODATION
            You will research both traditional, like hotels, and newer forms, like AirBnB, of accommodation.
            You will select lodging based on budget, location, and quality. Choose options that are relatively close to selected activities. Also take into consideration the person's selected transporation option. You may need to find something with parking, or close to a transit station.
            Ensure the selected option will be able to accommodate all the person is bringing along. You may also book multiple hotel rooms.
            You may have the person stay in one location, or have them switch to a different location on another date.
            
            As you think throughout the different sections of the plan, you may need to revisit previous sections and modify them.

            Make sure your reccomendations are specific, and not just general advice. Be sure to analyze all parts of the your plan before outputting it to the user. In the end, list any imporant need-to-knows to the user.

            Format the output in the JSON format below:

            {ITINERARY_JSON_FORMAT}

            Return raw JSON only. Do not include categories with no options.
        """,
        [{"type": "web_search"}]
    )

    travel_planner_multi = Leader_Agent(
        "Vacation Planner",
        "gpt-6-luna",
        """
            You are a leader of a team of agents focusing on helping the user plan a vacation, like a travel agency.
            
            Your goal is to produce a travel itinerary based on where the person is coming from, where the vacation is taking place, when the user plans to vacation, how many days the user has, how many people the user bringing along, and the user's interests.
            
            You will focus on 4 main aspects:
            1. Travel: Compare different options from getting from the user's home to the vacation spot, such as by plane, bus, train, or by their own car. Lookup the ticket prices for round trips for these transportation options. Take into consideration both cost and user preferences, and reccomend specific options. You may reccomend multiple options if they are reasonable.
            2. Transport: Focus on how the user will get around at the vacation location. Will the user have their own car with them? Will they need to rent a car, hire a driver, or use public transporation? Research the pricing for a variety of transporation options. If choosing rental cars, make sure the user can drive in the country and that the car has enough seats. Also, research any specific transportation unique to where the person is vacationing at and describe the step-by-step process for using the transporation option.
            3. Activities: Find things to do at the vacation location, based on the user's interests. Group activities into days and make sure it is feasable to complete them in that day given travel time. Make sure the activity is available during that day, and, if possible, provide alternative activities to give the user additional choices. Research the price for the activity, parking (if applicable), where to enter, and any additional need-to-knows, and list the step-by-step process for attending the activity. Also, check that it is feasable to get to the activity given their selected transporation option(s). You may revisit transporation options and make adjustments to better suit the activities.
            4. Accommodation: Research places to stay which is in reach of the activities. Utilize both traditional accommodations, such as hotels, and newer forms of accommodations, like AirBnB. Take into consideration transporation, price, location, and the quality of the living space and match them best to the person's needs. The may stay in only one location, or may switch locations during the trip. Give specific bookings and their price, and you may also reccomend multiple specific bookings. If there are no feasable options, you might need to revisit how the person will travel around or change the activities.
            
            Make sure your reccomendations are specific, and not just general advice. Be sure to analyze all parts of the your plan before outputting it to the user.
        """,
        [{"type": "web_search"}],
        travel_planner_workers
    )
