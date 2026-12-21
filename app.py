
import os
import asyncio
import streamlit as st
from pathlib import Path
from dotenv import load_dotenv

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_ext.models.openai import OpenAIChatCompletionClient

# Load API key from the current project folder
load_dotenv(
    dotenv_path=Path(__file__).parent / ".env",
    override=True
)

api_key = os.getenv("OPENAI_API_KEY")

st.set_page_config(
    page_title="SEO Multi-Agent System",
    layout="wide"
)

st.title("SEO Multi-Agent System using AutoGen")

if not api_key:
    st.error("OpenAI API key is missing. Check your .env file.")
    st.stop()

topic = st.text_input("Enter the topic")

audience = st.text_input("Target Audience")

content_type = st.selectbox(
    "Content Type",
    ["Blog Post", "Website Content", "Product Description"]
)


async def run_seo_agents(topic, audience, content_type):

    model_client = OpenAIChatCompletionClient(
        model="gpt-4o-mini",
        api_key=api_key
    )

    research_agent = AssistantAgent(
        name="Research_Agent",
        model_client=model_client,
        system_message=(
            "You are an SEO research expert. "
            "Identify relevant keywords, search intent "
            "and content ideas for the given topic."
        )
    )

    writer_agent = AssistantAgent(
        name="Writer_Agent",
        model_client=model_client,
        system_message=(
            "You are a professional content writer. "
            "Use the research findings to create engaging "
            "content for the target audience."
        )
    )

    seo_agent = AssistantAgent(
        name="SEO_Agent",
        model_client=model_client,
        system_message=(
            "You are an SEO optimization expert. "
            "Optimize the content with relevant keywords, "
            "headings, SEO title and meta description."
        )
    )

    review_agent = AssistantAgent(
        name="Review_Agent",
        model_client=model_client,
        system_message=(
            "You are a content reviewer. "
            "Review the optimized content for readability, "
            "quality and SEO. Return the final improved content."
        )
    )

    team = RoundRobinGroupChat(
        participants=[
            research_agent,
            writer_agent,
            seo_agent,
            review_agent
        ],
        max_turns=4
    )

    task = f"""
    Topic: {topic}
    Target Audience: {audience}
    Content Type: {content_type}

    Research, write, optimize and review the content.
    """

    try:
        result = await team.run(task=task)
        return result

    finally:
        await model_client.close()


if st.button("Generate SEO Content"):

    if not topic.strip() or not audience.strip():

        st.warning(
            "Please enter the topic and target audience."
        )

    else:

        try:

            with st.spinner("AI agents are working..."):

                result = asyncio.run(
                    run_seo_agents(
                        topic,
                        audience,
                        content_type
                    )
                )

            st.success(
                "SEO content generated successfully!"
            )

            st.subheader("Agent Outputs")

            for message in result.messages:

                if message.source != "user":

                    with st.expander(message.source):

                        st.markdown(message.content)

            st.subheader("Final SEO Content")

            st.markdown(result.messages[-1].content)

        except Exception as e:

            if "401" in str(e):

                st.error(
                    "Invalid OpenAI API key. "
                    "Please update your .env file."
                )

            else:

                st.error(
                    "An error occurred while generating content. "
                    "Please check your configuration and try again."
                )
