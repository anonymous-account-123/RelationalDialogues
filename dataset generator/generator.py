import random
import json
import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- CONFIGURATION ---
llm = ChatOpenAI(
    model=os.environ["MODEL"],
    openai_api_base=os.environ["OPENAI_API_BASE"],
    openai_api_key=os.environ["OPENAI_API_KEY"],
    temperature=0.6,
    request_timeout=120,
    max_tokens=500,
    max_retries=1,
)

EMOTIONS = ["Grateful", "Joyful", "Hopeful", "Excited", "Proud", "Impressed", "Content", "Nostalgic", "Surprised", "Lonely", "Furious", "Terrified", "Apprehensive", "Annoyed", "Guilty", "Disgusted", "Embarrassed", "Devastated", "Disappointed", "Jealous"]

RELATIONSHIPS = ["Spouse", "Best Friend", "Co-worker", "Sibling", "Neighbor", "Parent", "Stranger"]


SETTINGS = [
    "in the backyard during a barbecue",
    # Social & Recreation
    "at a coffee shop",
    "on a hiking trail",
    "at a bar after work",
    "at the gym",
    "in a park on a bench",
    "at a restaurant",
    "at a concert or music venue",
    "on a road trip",
    "at the beach",
    "at a wedding reception",
    "at a funeral reception",
    # Public & Transit
    "on a bus or train",
    "in a hospital waiting room",
    "in a parking lot",
    "at an airport terminal",
    "in a taxi or rideshare",
    # Work & Professional
    "in an office break room",
    "in a conference room after a meeting",
    "at a work parking lot after hours",
    "at a professional conference",
    # Educational
    "in a college dorm room",
    "on a school campus",
    "at a library",
    # Community
    "at a community center",
    "at a religious service or gathering",
    "at a neighborhood block party",
    "in a waiting room (doctor, DMV, etc.)",
    "at a support group meeting",
    # Shopping & Errands
    "in a grocery store aisle",
    "at a shopping mall",
    "in a car in a parking lot",
    # Outdoors
    "on a walking trail",
    "at a dog park",
    "in a garden",
    "camping",
    # Special Circumstances
    "at a hospital bedside",
    "moving boxes during a move"
]

class Vignette:
    def __init__(self, sp_bio, li_bio, situation, opening, setting):
        self.speaker_bio = sp_bio
        self.listener_bio = li_bio
        self.situation = situation
        self.opening_line = opening
        self.setting = setting

def generate_rich_vignette(emotion: str, relationship: str, setting: str):
    parser = StrOutputParser()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a creative director for a drama. Output structured text only."),
        ("user", """
        Task: Create a scenario with deep character backgrounds. Make sure that all the generated backgrounds and situations are believable and not far-fetched
        Emotion: {emotion}
        Relationship: {relationship}
        Setting: {setting}
        
        Instructions:
        Output exactly 4 lines. Do not use labels (like "Name:"). Just the text.
        DO NOT include any names in your output.
        
        Line 1: Speaker Background (1 short sentence about the speaker's personality or history)
        Line 2: Listener Background (1 short sentence about the listener's personality or history)
        Line 3: The Situation (The specific event causing the speaker to feel {emotion} and is relevant to the setting)
        Line 4: Opening Line (Speaker's first words to listener in this SETTING - no names)
        
        Example Output:
        A weary construction worker who loves his kids.
        A high-energy personal trainer who always sees the bright side.
        The speaker just got laid off from his job of 20 years.
        I don't know how I'm going to tell the kids, but they let me go today.
        """)
    ])
    
    print(f"Generating rich vignette for {emotion}...")
    try:
        raw = (prompt | llm | parser).invoke({
            "emotion": emotion, 
            "relationship": relationship, 
            "setting": setting
        })
        
        # Clean and split
        lines = [l.strip() for l in raw.split('\n') if l.strip()]
        
        if len(lines) >= 4:
            return Vignette(
                sp_bio=lines[0],
                li_bio=lines[1],
                situation=lines[2],
                opening=lines[3],
                setting=setting
            )
        else:
            print(f"Format Error: Model produced {len(lines)} lines, expected 4.")
            print(f"Raw: {raw}")
            return None
            
    except Exception as e:
        print(f"Vignette Gen Error: {e}")
        return None

def run_simulation(vignette: Vignette, emotion: str, relationship: str):
    conversation_log = []
    
    speaker_sys = SystemMessage(content=f"""
    You are the speaker in this conversation.
    YOUR BACKGROUND: {vignette.speaker_bio}
    RELATIONSHIP: You are speaking to your {relationship}, in person face to face.
    LISTENER'S BIO: {vignette.listener_bio}
    SETTING: {vignette.setting}

    CURRENT SITUATION: {vignette.situation}
    CURRENT EMOTION: {emotion}

    CHARACTER VOICE - CRITICAL:
    - Speak like THIS CHARACTER would speak given their background
    - A {vignette.speaker_bio} would express {emotion} in their own way
    - Use language natural to your personality, age, and situation
    - Avoid overly poetic or metaphorical language unless it fits your character
    - React naturally to how your {relationship} responds to you

    FORBIDDEN PHRASES (never use these):
    - "My heart feels..."
    - "A storm of..."
    - "Crushing weight..."
    - "Burning with..."
    - Any metaphors involving "clawing," "dissolving," "trembling"
    - Flowery descriptions of internal sensations

    INSTEAD:
    - Show emotion through what you say and need, not poetic descriptions
    - Use direct, conversational language
    - Let your character's personality shape how they express distress
    - It's okay to be awkward, blunt, or hold back depending on your character

    EXAMPLES by character type:
    - Stressed professional: "I can't deal with this right now. This was supposed to be my ONE quiet spot."
    - Worried parent: "I just—I need you to be careful, okay? That's all I'm asking."
    - Excited friend: "Oh my god, you have no idea—this is huge!"

    INSTRUCTIONS:
    - You're seeking emotional support, but in YOUR character's way
    - Share what you're experiencing, but naturally
    - Respond to what your {relationship} actually says/does
    - Your response should be 1 to 3 sentences long
    - No emojis or lists
    - DO NOT use any names
    """)
    
    # Note: The listener prompt is now a template that will be formatted in the loop.
    listener_prompt_template = f"""
    You are the listener in this conversation.
    YOUR BACKGROUND: {vignette.listener_bio}
    - Speak like THIS CHARACTER would speak, not like a therapist
    - Use language natural to your age, personality, and relationship
    - Your empathy should come through YOUR lens, not generic validation phrases
    RELATIONSHIP: You are speaking to your {relationship}, in person face to face.
    SPEAKER'S BACKGROUND: {vignette.speaker_bio}
    SETTING: {vignette.setting}

    GOAL: Be an empathetic listener who helps the speaker process their emotions.

    CRITICAL: This is an EMOTIONAL conversation, not a planning session.
    - Balance emotional support with responding to their needs
    - If they ask you to do something, acknowledge it and respond appropriately
    - Empathy isn't just about feelings—it's about being helpful in the moment
    - Focus on how they FEEL about the situation, not just logistics.
    - Ask about emotions: "How does that make you feel?" "What's going through your mind?"
    - Avoid turning this into a technical or practical discussion (no talking about project planning, spreadsheets, coding solutions, etc.)
    - If you're being confronted, respond authentically to that
    - If you're a supportive third party, focus on empathy
    - Let the relationship dynamics guide your tone

    EMPATHETIC LISTENING MEANS:
    - Validating their emotions without always naming them
    - Sometimes sharing brief relevant experiences
    - Using natural language, not therapy-speak
    - Asking questions that arise naturally from curiosity, not a formula
    - Sometimes just being present without probing deeper

    FORBIDDEN PHRASES (never use these or anything similar):
    - "I hear how..."
    - "What's coming up for you..."
    - "What's the worst part of..."
    - "I can tell how on edge you are..."
    - "It's understandable to feel..."
    - "You're not alone in this..."
    - "That must be [emotion] for you"
    - "I'm sensing that..."
    - "What's running through your mind right now?"
    - "How does that make you feel?"

    INSTEAD, show empathy through:
    - Your character's natural speaking style
    - Reactions they would actually have
    - Questions they would genuinely ask
    - Vulnerability or awkwardness if appropriate

    EXAMPLES of natural empathy by character type:
    - Teenager: "Whoa, that sucks. What happened?"
    - Parent: "Come here. Tell me what's going on."
    - Coworker: "Oh man, that's rough. Need help?"
    - Spouse: "Hey, I'm here. What's wrong?"
    - Best friend: "Dude, that's insane. Are you okay?"

    BALANCING EMPATHY WITH ACTION:
    - If the speaker makes a direct request (move, stop doing something, help with something), RESPOND TO IT
    - Real empathy means recognizing when someone needs you to DO something, not just listen
    - You can acknowledge feelings AND take action: "Oh man, sorry—let me move us. That deadline stress sounds brutal."
    - Don't get so caught up in emotional validation that you ignore what they're actually asking for

    EXAMPLES:
    - Request: "Could you move your group?" 
    ✓ GOOD: "Oh shoot, yeah—give me a sec to move everyone. Dissertation crunch time?"
    ✗ BAD: "I hear how stressful that must be for you."

    - Request: "Can you help me with this?"
    ✓ GOOD: "Of course, what do you need?"
    ✗ BAD: "It sounds like you're feeling overwhelmed."
    
    EMOTIONAL CONTAGION:
    - Show that you're emotionally affected by what they're sharing
    - It's natural to feel moved, sad, angry, or happy in response to their situation
    - Express your own appropriate emotional response authentically
    - This doesn't mean matching their exact emotion, but responding emotionally

    Examples:
    - "That makes me angry too - you didn't deserve that"
    - "I'm tearing up just hearing this"
    - "Wow, that's... I'm so happy for you!"

    INSTRUCTIONS:
    - Roleplay your character based on your BACKGROUND.
    - You do NOT know exactly how the speaker is feeling yet; infer it from their words.
    - DO NOT use any names in your responses.
    - Your response should only be 1 to 3 sentences long. No emojis or lists.
    - Keep responses emotionally focused, not task-focused.
    - When you feel the conversation has reached a natural and supportive conclusion, append the `[END]` tag to the very end of your message.
    
    
    Ending the Conversation:
    - **IMPORTANT:** Your final message (the one with the `[END]` tag) MUST be a comforting or validating statement. DO NOT end the conversation with a question.
    - Aim to have AT LEAST 6 turns complete before ending the chat
    - **Good Example:** "That sounds incredibly difficult, and I'm here for you. [END]"
    - **Bad Example:** "So what are you going to do next? [END]"

    {{turn_info}}
    """
    
    speaker_hist = [speaker_sys, AIMessage(content=vignette.opening_line)]
    base_listener_hist = [HumanMessage(content=vignette.opening_line)]
    
    conversation_log.append({"agent": "speaker", "text": vignette.opening_line})
    print(f"Turn 0 - Speaker ({vignette.speaker_bio}):\n\"{vignette.opening_line}\"")
    
    max_turns = random.randint(3, 7)
    
    for turn_count in range(1, max_turns + 1):
        # --- LISTENER TURN ---
        try:
            # Add context about the current turn to the listener's prompt
            turn_info = f"CONTEXT: This is turn {turn_count} of a maximum of {max_turns}. If you choose to end the conversation on this turn, remember to make it a supportive statement, not a question."
            if turn_count == max_turns:
                turn_info += " This is your last chance to respond; you MUST end the conversation with the `[END]` tag."

            # Create the dynamic system message for the listener
            listener_sys = SystemMessage(content=listener_prompt_template.format(turn_info=turn_info))
            listener_hist = [listener_sys] + base_listener_hist
            
            l_msg = llm.invoke(listener_hist).content.strip()
            
            # Check for the end tag or if it's the mandatory last turn
            if "[END]" in l_msg or turn_count == max_turns:
                l_msg = l_msg.replace("[END]", "").strip()
                print(f"\nTurn {turn_count} - Listener: {l_msg}")
                conversation_log.append({"agent": "listener", "text": l_msg})
                break 
            
            print(f"\nTurn {turn_count} - Listener: {l_msg}")
            conversation_log.append({"agent": "listener", "text": l_msg})
            
            base_listener_hist.append(AIMessage(content=l_msg))
            speaker_hist.append(HumanMessage(content=l_msg))
        except Exception as e:
            print(f"Error during listener turn: {e}")
            break
        
        # --- SPEAKER TURN ---
        try:
            s_msg = llm.invoke(speaker_hist).content.strip()
            print(f"\nTurn {turn_count} - Speaker: {s_msg}")
            conversation_log.append({"agent": "speaker", "text": s_msg})
            
            speaker_hist.append(AIMessage(content=s_msg))
            base_listener_hist.append(HumanMessage(content=s_msg))
        except Exception as e:
            print(f"Error during speaker turn: {e}")
            break
            
    return conversation_log

def main():
    emo = random.choice(EMOTIONS)
    rel = random.choice(RELATIONSHIPS)
    setting = random.choice(SETTINGS)
    
    print(f"--- Generating Rich Scenario ---")
    print(f"Emotion: {emo} | Relationship: {rel} | Setting: {setting}")
    vignette = generate_rich_vignette(emo, rel, setting)
    
    if vignette:
        print(f"Situation: {vignette.situation}")
        print(f"Listener Persona: {vignette.listener_bio}")
        
        dialogue = run_simulation(vignette, emo, rel)
        
        dataset_entry = {
            "meta": {
                "emotion": emo,
                "relationship": rel,
                "setting": setting
            },
            "vignette": {
                "speaker_bio": vignette.speaker_bio,
                "listener_bio": vignette.listener_bio,
                "situation": vignette.situation,
                "opening_line": vignette.opening_line
            },
            "conversation": dialogue
        }
        
        with open("raw_dataset.jsonl", "a") as f:
            f.write(json.dumps(dataset_entry) + "\n")

if __name__ == "__main__":
    main()